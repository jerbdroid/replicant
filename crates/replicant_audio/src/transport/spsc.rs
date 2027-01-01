//! Lock-free, bounded, single-producer single-consumer (SPSC) ring buffer.
//!
//! Preallocated once at construction; zero heap allocations and zero locks during
//! `try_push` / `try_pop`.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[repr(align(64))]
struct CachePadded<T>(T);

struct SpscInner<T> {
    buffer: Box<[UnsafeCell<MaybeUninit<T>>]>,
    mask: usize,
    head: CachePadded<AtomicUsize>, // written by consumer, read by producer
    tail: CachePadded<AtomicUsize>, // written by producer, read by consumer
}

// SAFETY: Access to individual slots is strictly partitioned between the single producer
// and single consumer via `Acquire`/`Release` ordering on `head` and `tail`.
unsafe impl<T: Send> Send for SpscInner<T> {}
unsafe impl<T: Send> Sync for SpscInner<T> {}

impl<T> Drop for SpscInner<T> {
    fn drop(&mut self) {
        let mut head = self.head.0.load(Ordering::Relaxed);
        let tail = self.tail.0.load(Ordering::Relaxed);
        while head != tail {
            let idx = head & self.mask;
            // SAFETY: Every index in `[head, tail)` was initialized by the producer and not yet popped.
            unsafe {
                (*self.buffer[idx].get()).assume_init_drop();
            }
            head = head.wrapping_add(1);
        }
    }
}

/// Producer half of a bounded lock-free SPSC ring buffer.
pub struct SpscProducer<T> {
    inner: Arc<SpscInner<T>>,
}

/// Consumer half of a bounded lock-free SPSC ring buffer.
pub struct SpscConsumer<T> {
    inner: Arc<SpscInner<T>>,
}

/// Creates a bounded SPSC ring buffer with capacity rounded up to a power of two (minimum 2).
#[must_use]
pub fn spsc_channel<T>(min_capacity: usize) -> (SpscProducer<T>, SpscConsumer<T>) {
    let cap = min_capacity.max(2).next_power_of_two();
    let mut vec = Vec::with_capacity(cap);
    for _ in 0..cap {
        vec.push(UnsafeCell::new(MaybeUninit::uninit()));
    }
    let inner = Arc::new(SpscInner {
        buffer: vec.into_boxed_slice(),
        mask: cap - 1,
        head: CachePadded(AtomicUsize::new(0)),
        tail: CachePadded(AtomicUsize::new(0)),
    });
    (
        SpscProducer {
            inner: Arc::clone(&inner),
        },
        SpscConsumer { inner },
    )
}

impl<T> SpscProducer<T> {
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.inner.buffer.len()
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        let tail = self.inner.tail.0.load(Ordering::Relaxed);
        let head = self.inner.head.0.load(Ordering::Acquire);
        tail.wrapping_sub(head)
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    #[must_use]
    pub fn available_space(&self) -> usize {
        self.capacity().saturating_sub(self.len())
    }

    /// Attempts to push `value` without blocking or allocating.
    /// Returns `Err(value)` if the ring is full.
    #[inline]
    pub fn try_push(&mut self, value: T) -> Result<(), T> {
        let tail = self.inner.tail.0.load(Ordering::Relaxed);
        let head = self.inner.head.0.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= self.capacity() {
            return Err(value);
        }
        let idx = tail & self.inner.mask;
        // SAFETY: `tail - head < capacity`, so slot `idx` is not readable by the consumer.
        unsafe {
            (*self.inner.buffer[idx].get()).write(value);
        }
        self.inner
            .tail
            .0
            .store(tail.wrapping_add(1), Ordering::Release);
        Ok(())
    }
}

impl<T> SpscConsumer<T> {
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.inner.buffer.len()
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        let tail = self.inner.tail.0.load(Ordering::Acquire);
        let head = self.inner.head.0.load(Ordering::Relaxed);
        tail.wrapping_sub(head)
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Attempts to pop the oldest element without blocking or allocating.
    #[inline]
    pub fn try_pop(&mut self) -> Option<T> {
        let head = self.inner.head.0.load(Ordering::Relaxed);
        let tail = self.inner.tail.0.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let idx = head & self.inner.mask;
        // SAFETY: `head != tail` observed with `Acquire` proves the producer finished writing `idx`.
        let value = unsafe { (*self.inner.buffer[idx].get()).assume_init_read() };
        self.inner
            .head
            .0
            .store(head.wrapping_add(1), Ordering::Release);
        Some(value)
    }
}
