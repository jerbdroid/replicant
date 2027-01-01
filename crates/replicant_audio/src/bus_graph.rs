//! Phase 5: Immutable compiled bus DAG/tree and zero-allocation atomic block-boundary swaps.
//!
//! Main thread compiles a [`BusGraphConfig`] into a preallocated [`CompiledBusGraph`] (validating
//! acyclicity, parent references, and `max_buses`/`max_dsp_nodes_per_bus`), publishes it via
//! [`SharedBusGraphSwap`], and submits `CriticalControlCmd::SwapBusGraph`. The RT mixer swaps
//! pointers in O(1) and returns the old graph for main-thread deallocation (zero RT `Drop`).

use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicPtr, Ordering};

use serde::{Deserialize, Serialize};

use crate::dsp::{DspEffect, DspEffectSpec, LookaheadLimiter};
use crate::mixer::MIXER_SUB_BLOCK_FRAMES;
use crate::types::{AudioBusId, AudioError, BusParams};

/// Declarative configuration for a single mixer bus node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BusNodeConfig {
    pub id: AudioBusId,
    /// `None` only for `AudioBusId::MASTER` (bus 0); all other buses route to a parent bus.
    pub parent: Option<AudioBusId>,
    #[serde(default)]
    pub initial_params: BusParams,
    #[serde(default)]
    pub effects: Vec<DspEffectSpec>,
}

/// Declarative mixer bus tree/DAG configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BusGraphConfig {
    pub buses: Vec<BusNodeConfig>,
    /// When `true`, `Master` uses [`LookaheadLimiter`]; when `false`, uses `soft_clip_master`.
    #[serde(default)]
    pub use_lookahead_limiter: bool,
}

impl Default for BusGraphConfig {
    fn default() -> Self {
        Self::default_tree()
    }
}

impl BusGraphConfig {
    /// Standard Replicant bus tree: `Master` ← `Music`, `Sfx`, `Ambience`, `Voice`, `Ui`.
    #[must_use]
    pub fn default_tree() -> Self {
        Self {
            buses: vec![
                BusNodeConfig {
                    id: AudioBusId::MASTER,
                    parent: None,
                    initial_params: BusParams::default(),
                    effects: Vec::new(),
                },
                BusNodeConfig {
                    id: AudioBusId::MUSIC,
                    parent: Some(AudioBusId::MASTER),
                    initial_params: BusParams::default(),
                    effects: Vec::new(),
                },
                BusNodeConfig {
                    id: AudioBusId::SFX,
                    parent: Some(AudioBusId::MASTER),
                    initial_params: BusParams::default(),
                    effects: Vec::new(),
                },
                BusNodeConfig {
                    id: AudioBusId::AMBIENCE,
                    parent: Some(AudioBusId::MASTER),
                    initial_params: BusParams::default(),
                    effects: Vec::new(),
                },
                BusNodeConfig {
                    id: AudioBusId::VOICE,
                    parent: Some(AudioBusId::MASTER),
                    initial_params: BusParams::default(),
                    effects: Vec::new(),
                },
                BusNodeConfig {
                    id: AudioBusId::UI,
                    parent: Some(AudioBusId::MASTER),
                    initial_params: BusParams::default(),
                    effects: Vec::new(),
                },
            ],
            use_lookahead_limiter: false,
        }
    }

    /// Validates acyclicity and limits, then compiles into a preallocated [`CompiledBusGraph`].
    pub fn compile(
        &self,
        generation: u64,
        sample_rate: u32,
        max_buses: usize,
        max_dsp_nodes_per_bus: usize,
    ) -> Result<CompiledBusGraph, AudioError> {
        let cap = max_buses.max(1);
        let mut nodes: Vec<Option<CompiledBusNode>> = (0..cap).map(|_| None).collect();
        let mut parents: Vec<Option<usize>> = vec![None; cap];

        for cfg in &self.buses {
            let idx = cfg.id.0 as usize;
            if idx >= cap {
                return Err(AudioError::InvalidBus(cfg.id));
            }
            if cfg.effects.len() > max_dsp_nodes_per_bus {
                return Err(AudioError::InvalidParameters(
                    "bus exceeds max_dsp_nodes_per_bus",
                ));
            }
            if idx == 0 && cfg.parent.is_some() {
                return Err(AudioError::InvalidParameters(
                    "Master bus (id 0) must not have a parent",
                ));
            }
            if let Some(p) = cfg.parent
                && (p.0 as usize) >= cap
            {
                return Err(AudioError::InvalidBus(p));
            }
            let parent_idx = cfg.parent.map(|p| p.0 as usize);
            parents[idx] = parent_idx;

            let effects: Vec<Box<dyn DspEffect>> =
                cfg.effects.iter().map(|spec| spec.build(sample_rate)).collect();

            nodes[idx] = Some(CompiledBusNode {
                parent: parent_idx,
                initial_params: cfg.initial_params,
                effects: effects.into_boxed_slice(),
                sub_block: vec![0.0_f32; MIXER_SUB_BLOCK_FRAMES * 2].into_boxed_slice(),
                peak_level: 0.0,
            });
        }

        // Ensure Master (bus 0) always exists.
        if nodes[0].is_none() {
            nodes[0] = Some(CompiledBusNode {
                parent: None,
                initial_params: BusParams::default(),
                effects: Vec::new().into_boxed_slice(),
                sub_block: vec![0.0_f32; MIXER_SUB_BLOCK_FRAMES * 2].into_boxed_slice(),
                peak_level: 0.0,
            });
        }

        // Validate parent existence and reject routing cycles; compute leaf-to-root topo order.
        let mut depths = vec![0usize; cap];
        for idx in 0..cap {
            if nodes[idx].is_none() {
                continue;
            }
            let mut cur = parents[idx];
            let mut steps = 0usize;
            while let Some(p) = cur {
                if p == idx || steps > cap {
                    return Err(AudioError::InvalidParameters(
                        "bus routing graph contains a cycle",
                    ));
                }
                if nodes[p].is_none() {
                    return Err(AudioError::InvalidBus(AudioBusId(p as u16)));
                }
                steps += 1;
                cur = parents[p];
            }
            depths[idx] = steps;
        }

        let mut active_indices: Vec<usize> = (0..cap).filter(|&i| nodes[i].is_some()).collect();
        // Sort deepest leaves first so children always accumulate into parents before parent DSP runs.
        active_indices.sort_by(|&a, &b| depths[b].cmp(&depths[a]).then_with(|| a.cmp(&b)));

        let limiter = if self.use_lookahead_limiter {
            Some(LookaheadLimiter::new(sample_rate, 5.0, 50.0))
        } else {
            None
        };

        Ok(CompiledBusGraph {
            generation,
            nodes: nodes.into_boxed_slice(),
            topo_order: active_indices.into_boxed_slice(),
            limiter,
        })
    }
}

/// Preallocated runtime state for one bus inside [`CompiledBusGraph`].
pub struct CompiledBusNode {
    pub parent: Option<usize>,
    pub initial_params: BusParams,
    pub effects: Box<[Box<dyn DspEffect>]>,
    pub sub_block: Box<[f32]>,
    pub peak_level: f32,
}

/// Immutable-topology, preallocated runtime bus graph owned by `RealTimeMixer`.
pub struct CompiledBusGraph {
    pub generation: u64,
    pub nodes: Box<[Option<CompiledBusNode>]>,
    /// Leaf-to-root topological evaluation order (children before parents; Master last).
    pub topo_order: Box<[usize]>,
    pub limiter: Option<LookaheadLimiter>,
}

/// Lock-free atomic pointer mailbox for O(1) `CompiledBusGraph` swaps and deferred
/// main-thread deallocation (zero allocations / zero `Drop` on RT thread).
pub struct SharedBusGraphSwap {
    incoming: AtomicPtr<CompiledBusGraph>,
    retired: AtomicPtr<CompiledBusGraph>,
}

impl SharedBusGraphSwap {
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            incoming: AtomicPtr::new(ptr::null_mut()),
            retired: AtomicPtr::new(ptr::null_mut()),
        })
    }

    /// Main thread: stages a newly compiled graph for RT pickup.
    /// Any previously staged (unconsumed) graph is returned for immediate main-thread drop.
    pub fn main_stage_graph(&self, graph: Box<CompiledBusGraph>) -> Option<Box<CompiledBusGraph>> {
        let raw = Box::into_raw(graph);
        let prev = self.incoming.swap(raw, Ordering::AcqRel);
        if prev.is_null() {
            None
        } else {
            // SAFETY: `prev` was created by `Box::into_raw` and never taken by RT.
            Some(unsafe { Box::from_raw(prev) })
        }
    }

    /// Main thread: reclaims a retired graph dropped off by the RT mixer.
    pub fn main_take_retired(&self) -> Option<Box<CompiledBusGraph>> {
        let raw = self.retired.swap(ptr::null_mut(), Ordering::AcqRel);
        if raw.is_null() {
            None
        } else {
            // SAFETY: `raw` was placed by RT via `rt_swap_graph` and is no longer accessed by RT.
            Some(unsafe { Box::from_raw(raw) })
        }
    }

    /// RT thread: O(1) pointer swap! Returns `Some(new_graph)` if a staged graph is available
    /// AND the retired slot is free to receive `old_graph` without dropping on the RT thread.
    pub fn rt_try_swap(
        &self,
        current: &mut Box<CompiledBusGraph>,
    ) -> Option<u64> {
        // Never drop an old graph on the RT thread: only swap if `retired` slot is empty.
        if !self.retired.load(Ordering::Acquire).is_null() {
            return None;
        }
        let incoming_raw = self.incoming.swap(ptr::null_mut(), Ordering::AcqRel);
        if incoming_raw.is_null() {
            return None;
        }
        // SAFETY: `incoming_raw` was created via `Box::into_raw` on main thread.
        let new_graph = unsafe { Box::from_raw(incoming_raw) };
        let old_graph = std::mem::replace(current, new_graph);
        let old_gen = old_graph.generation;
        let old_raw = Box::into_raw(old_graph);
        let prev_ret = self.retired.swap(old_raw, Ordering::AcqRel);
        debug_assert!(prev_ret.is_null());
        Some(old_gen)
    }
}

impl Drop for SharedBusGraphSwap {
    fn drop(&mut self) {
        let inc = *self.incoming.get_mut();
        if !inc.is_null() {
            // SAFETY: Owned exclusively during Drop.
            unsafe { drop(Box::from_raw(inc)) };
        }
        let ret = *self.retired.get_mut();
        if !ret.is_null() {
            // SAFETY: Owned exclusively during Drop.
            unsafe { drop(Box::from_raw(ret)) };
        }
    }
}
