//! A small thread pool for very short jobs.
//!
//! One token needs about 150 parallel steps, each lasting microseconds, so
//! waking sleeping threads every time would cost more than the work itself.
//! Workers therefore wait actively for a moment and only then go to sleep.

use std::{
    cell::UnsafeCell,
    hint,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering::*},
    },
    thread::JoinHandle,
};

type Job = *const (dyn Fn(usize) + Sync);

struct Shared {
    job: UnsafeCell<Option<Job>>,
    tasks: AtomicUsize,
    next: AtomicUsize,
    /// Goes up by one for every job.
    epoch: AtomicUsize,
    busy: AtomicUsize,
    sleeping: AtomicUsize,
    panicked: AtomicBool,
    stop: AtomicBool,
    lock: Mutex<()>,
    wake: Condvar,
}

// SAFETY: `job` is written only while no worker is busy, and read only after
// the epoch change that publishes it (see `run`).
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

impl Shared {
    fn work(&self, f: &(dyn Fn(usize) + Sync)) {
        let total = self.tasks.load(Relaxed);
        loop {
            let i = self.next.fetch_add(1, Relaxed);
            if i >= total {
                return;
            }
            f(i);
        }
    }

    fn worker(&self) {
        let mut seen = 0;
        loop {
            let mut spins = 0;
            while self.epoch.load(Acquire) == seen {
                spins += 1;
                if spins < 20_000 {
                    hint::spin_loop();
                    continue;
                }
                let mut guard = self.lock.lock().unwrap();
                self.sleeping.fetch_add(1, SeqCst);
                while self.epoch.load(SeqCst) == seen {
                    guard = self.wake.wait(guard).unwrap();
                }
                self.sleeping.fetch_sub(1, SeqCst);
            }
            seen = seen.wrapping_add(1);
            if self.stop.load(Acquire) {
                return;
            }
            // SAFETY: `run` keeps the closure alive until `busy` reaches zero.
            let f = unsafe { &*(*self.job.get()).expect("job is set") };
            if catch_unwind(AssertUnwindSafe(|| self.work(f))).is_err() {
                self.panicked.store(true, Release);
            }
            self.busy.fetch_sub(1, Release);
        }
    }
}

pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl Pool {
    /// `threads` counts the calling thread too.
    pub fn new(threads: usize) -> Self {
        let shared = Arc::new(Shared {
            job: UnsafeCell::new(None),
            tasks: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
            epoch: AtomicUsize::new(0),
            busy: AtomicUsize::new(0),
            sleeping: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            lock: Mutex::new(()),
            wake: Condvar::new(),
        });
        let workers = (1..threads.max(1))
            .map(|_| {
                let s = shared.clone();
                std::thread::spawn(move || s.worker())
            })
            .collect();
        Self { shared, workers }
    }

    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    fn publish(&self) {
        self.shared.epoch.fetch_add(1, SeqCst);
        if self.shared.sleeping.load(SeqCst) > 0 {
            let _guard = self.shared.lock.lock().unwrap();
            self.shared.wake.notify_all();
        }
    }

    /// Runs `f(0)`, `f(1)`, ... `f(tasks - 1)` across the threads and waits.
    /// Needs `&mut self` so that two jobs can never overlap.
    pub fn run(&mut self, tasks: usize, f: impl Fn(usize) + Sync) {
        if self.workers.is_empty() || tasks <= 1 {
            (0..tasks).for_each(f);
            return;
        }
        let s = &*self.shared;
        let short: *const (dyn Fn(usize) + Sync + '_) = &f;
        // SAFETY: only the lifetime changes; we wait for every worker below,
        // even if this thread's share of the work panics.
        let job: Job = unsafe { std::mem::transmute(short) };
        // SAFETY: no worker is busy, because the previous `run` waited.
        unsafe { *s.job.get() = Some(job) };
        s.tasks.store(tasks, Relaxed);
        s.next.store(0, Relaxed);
        s.busy.store(self.workers.len(), Relaxed);
        self.publish();
        let mine = catch_unwind(AssertUnwindSafe(|| s.work(&f)));
        while s.busy.load(Acquire) != 0 {
            hint::spin_loop();
        }
        if let Err(e) = mine {
            std::panic::resume_unwind(e);
        }
        assert!(!s.panicked.swap(false, AcqRel), "a worker thread panicked");
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Release);
        self.publish();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_every_task_exactly_once() {
        let mut pool = Pool::new(4);
        for round in 0..2_000 {
            let n = round % 37;
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            pool.run(n, |i| {
                hits[i].fetch_add(1, Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Relaxed) == 1));
            if round % 500 == 0 {
                // Long enough for the workers to fall asleep.
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
    }

    #[test]
    fn survives_a_panic() {
        let mut pool = Pool::new(3);
        let r = catch_unwind(AssertUnwindSafe(|| pool.run(50, |i| assert!(i != 25))));
        assert!(r.is_err());
        let sum = AtomicUsize::new(0);
        pool.run(10, |i| {
            sum.fetch_add(i, Relaxed);
        });
        assert_eq!(sum.into_inner(), 45);
    }
}
