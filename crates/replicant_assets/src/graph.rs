use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;

use replicant_io::VfsUri;

use crate::handle::UntypedAssetId;

/// Node in [`AssetGraph`]: either a managed typed asset or a raw VFS file dependency
/// (such as a `.bin` buffer or a shared `.slang` header).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum GraphNode {
    Asset(UntypedAssetId),
    RawFile(VfsUri),
}

impl fmt::Display for GraphNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Asset(id) => write!(f, "{id:?}"),
            Self::RawFile(uri) => write!(f, "{uri}"),
        }
    }
}

/// Directed acyclic dependency graph between managed assets and raw VFS files.
///
/// Edge direction: `parent -> child` means "`parent` depends on `child`".
/// - Forward queries (`dependencies`) support transitive readiness (`is_loaded_with_deps`).
/// - Reverse queries (`dependents`, `transitive_dependents_topo`) drive hot-reload cascades
///   in bottom-up topological order (leaves first).
#[derive(Debug, Default)]
pub struct AssetGraph {
    deps: HashMap<GraphNode, HashSet<GraphNode>>,
    rev_deps: HashMap<GraphNode, HashSet<GraphNode>>,
}

impl AssetGraph {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a directed dependency `parent -> child`, rejecting cycles before mutating the graph.
    ///
    /// On cycle detection, returns `Err(cycle_path)` describing the loop from `parent` back to `parent`.
    pub fn add_dependency(
        &mut self,
        parent: GraphNode,
        child: GraphNode,
    ) -> Result<(), Vec<GraphNode>> {
        if parent == child {
            return Err(vec![parent.clone(), child]);
        }
        if let Some(mut path) = self.find_path(&child, &parent) {
            path.insert(0, parent);
            return Err(path);
        }

        self.deps
            .entry(parent.clone())
            .or_default()
            .insert(child.clone());
        self.rev_deps.entry(child).or_default().insert(parent);
        Ok(())
    }

    /// Atomically replaces all outgoing dependencies of `parent` with `new_children`.
    ///
    /// Validates that no cycle would be created before mutating the graph.
    pub fn replace_dependencies(
        &mut self,
        parent: GraphNode,
        new_children: impl IntoIterator<Item = GraphNode>,
    ) -> Result<(), Vec<GraphNode>> {
        let new_set: HashSet<GraphNode> = new_children.into_iter().collect();

        // Validate against the current graph (any path from a new child back to parent
        // cannot use parent's old outgoing edges without already passing through parent).
        for child in &new_set {
            if *child == parent {
                return Err(vec![parent.clone(), child.clone()]);
            }
            if let Some(mut path) = self.find_path(child, &parent) {
                path.insert(0, parent);
                return Err(path);
            }
        }

        // Remove old outgoing edges.
        if let Some(old_children) = self.deps.remove(&parent) {
            for old_child in old_children {
                if let Some(rev) = self.rev_deps.get_mut(&old_child) {
                    rev.remove(&parent);
                    if rev.is_empty() {
                        self.rev_deps.remove(&old_child);
                    }
                }
            }
        }

        // Insert new outgoing edges.
        if !new_set.is_empty() {
            for child in &new_set {
                self.rev_deps
                    .entry(child.clone())
                    .or_default()
                    .insert(parent.clone());
            }
            self.deps.insert(parent, new_set);
        }

        Ok(())
    }

    /// Removes `node` and all incident incoming/outgoing edges from the graph.
    pub fn remove_node(&mut self, node: &GraphNode) {
        if let Some(children) = self.deps.remove(node) {
            for child in children {
                if let Some(rev) = self.rev_deps.get_mut(&child) {
                    rev.remove(node);
                    if rev.is_empty() {
                        self.rev_deps.remove(&child);
                    }
                }
            }
        }
        if let Some(parents) = self.rev_deps.remove(node) {
            for parent in parents {
                if let Some(children) = self.deps.get_mut(&parent) {
                    children.remove(node);
                    if children.is_empty() {
                        self.deps.remove(&parent);
                    }
                }
            }
        }
    }

    /// Returns all direct dependencies (`child` nodes) of `parent`.
    pub fn dependencies(&self, parent: &GraphNode) -> impl Iterator<Item = &GraphNode> {
        self.deps.get(parent).into_iter().flat_map(|s| s.iter())
    }

    /// Returns all direct dependents (`parent` nodes) that rely on `child`.
    pub fn dependents(&self, child: &GraphNode) -> impl Iterator<Item = &GraphNode> {
        self.rev_deps.get(child).into_iter().flat_map(|s| s.iter())
    }

    #[must_use]
    pub fn has_dependents(&self, child: &GraphNode) -> bool {
        self.rev_deps.get(child).is_some_and(|s| !s.is_empty())
    }

    /// Collects all transitive dependencies reachable from `root` (excluding `root`).
    #[must_use]
    pub fn transitive_dependencies(&self, root: &GraphNode) -> Vec<GraphNode> {
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();
        let mut out = Vec::new();

        for child in self.dependencies(root) {
            if visited.insert(child.clone()) {
                queue.push_back(child.clone());
            }
        }

        while let Some(node) = queue.pop_front() {
            for child in self.dependencies(&node) {
                if visited.insert(child.clone()) {
                    queue.push_back(child.clone());
                }
            }
            out.push(node);
        }
        out
    }

    /// Returns all nodes transitively depending on `changed` (excluding `changed` itself)
    /// in **bottom-up topological order**: if `A` depends on `B` and `B` depends on `changed`,
    /// `B` is returned before `A` so reloads cascade cleanly from leaves to roots.
    #[must_use]
    pub fn transitive_dependents_topo(&self, changed: &GraphNode) -> Vec<GraphNode> {
        // 1. Collect affected subgraph via reverse BFS from `changed`.
        let mut affected = HashSet::new();
        let mut queue = VecDeque::new();

        for parent in self.dependents(changed) {
            if affected.insert(parent.clone()) {
                queue.push_back(parent.clone());
            }
        }
        while let Some(node) = queue.pop_front() {
            for parent in self.dependents(&node) {
                if affected.insert(parent.clone()) {
                    queue.push_back(parent.clone());
                }
            }
        }

        if affected.is_empty() {
            return Vec::new();
        }

        // 2. Kahn's algorithm on the affected subgraph (edges directed child -> parent).
        let mut in_degree: HashMap<GraphNode, usize> = HashMap::with_capacity(affected.len());
        for node in &affected {
            let deg = self
                .dependencies(node)
                .filter(|dep| affected.contains(*dep))
                .count();
            in_degree.insert(node.clone(), deg);
        }

        let mut ready: VecDeque<GraphNode> = in_degree
            .iter()
            .filter(|&(_, &deg)| deg == 0)
            .map(|(n, _)| n.clone())
            .collect();

        let mut ordered = Vec::with_capacity(affected.len());
        while let Some(node) = ready.pop_front() {
            for parent in self.dependents(&node) {
                if let Some(deg) = in_degree.get_mut(parent) {
                    *deg = deg.saturating_sub(1);
                    if *deg == 0 {
                        ready.push_back(parent.clone());
                    }
                }
            }
            ordered.push(node);
        }

        ordered
    }

    fn find_path(&self, start: &GraphNode, target: &GraphNode) -> Option<Vec<GraphNode>> {
        let mut visited = HashSet::new();
        let mut stack = vec![(start.clone(), vec![start.clone()])];

        while let Some((current, path)) = stack.pop() {
            if &current == target {
                return Some(path);
            }
            if !visited.insert(current.clone()) {
                continue;
            }
            for next in self.dependencies(&current) {
                let mut next_path = path.clone();
                next_path.push(next.clone());
                stack.push((next.clone(), next_path));
            }
        }
        None
    }
}
