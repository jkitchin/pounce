//! gh#1356: the large blocks `NlTnlpBuilder::add_rows` allocates while a
//! model whose summands reach shared bodies streams in a chunk at a time.
//!
//! Tracing that issue's macOS footprint regression found two things the
//! taping builder did per chunk or per build that the tree-keeping builder
//! does not. The footprint itself came from the first, the summand form
//! store (`nl_lowered.rs`, `LoweredSummands::push_form` and
//! `release_forms_from`, pinned by that module's unit tests, and measured
//! end to end only by `python/benchmarks/builder_memory_probe.py`, since a
//! footprint can only be read off a whole process).
//!
//! The second is pinned here. The replay scratch, two `u32` per body *in
//! the model*, was made afresh, zeroed and freed in every `add_rows`: an
//! `O(bodies)` cost per chunk on any platform, and past 32768 bodies a
//! large block allocated and freed per chunk. A counting global allocator
//! tallies, on this thread only, every block of at least 128 KiB allocated
//! (a moving `realloc` allocates one). See `tape_gradient_no_alloc.rs` for
//! why the counters are thread-local.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use pounce_nl::nl_reader::{BinOp, Expr, NlTnlpBuilder, UnaryOp};

/// macOS arm64's small/large boundary, and glibc's initial `mmap` threshold.
const LARGE: usize = 128 << 10;

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static LARGE_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static LARGE_FREED: Cell<usize> = const { Cell::new(0) };
    static MAX_FREED: Cell<usize> = const { Cell::new(0) };
}

fn counting() -> bool {
    COUNTING.try_with(|c| c.get()).unwrap_or(false)
}

fn on_alloc(size: usize) {
    if size >= LARGE && counting() {
        let _ = LARGE_ALLOCS.try_with(|n| n.set(n.get() + 1));
    }
}

fn on_free(size: usize) {
    if size >= LARGE && counting() {
        let _ = LARGE_FREED.try_with(|n| n.set(n.get() + size));
        let _ = MAX_FREED.try_with(|n| n.set(n.get().max(size)));
    }
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        on_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        on_alloc(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        on_free(layout.size());
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let q = unsafe { System.realloc(ptr, layout, new_size) };
        if !q.is_null() && q != ptr {
            on_alloc(new_size);
            on_free(layout.size());
        }
        q
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[derive(Debug, Default, Clone, Copy)]
struct Tally {
    allocs: usize,
    freed: usize,
    max_freed: usize,
}

/// Run `f` with this thread's counters open, and return what it did.
fn tally<T>(f: impl FnOnce() -> T) -> (T, Tally) {
    LARGE_ALLOCS.with(|n| n.set(0));
    LARGE_FREED.with(|n| n.set(0));
    MAX_FREED.with(|n| n.set(0));
    COUNTING.with(|c| c.set(true));
    let out = f();
    COUNTING.with(|c| c.set(false));
    let t = Tally {
        allocs: LARGE_ALLOCS.with(|n| n.get()),
        freed: LARGE_FREED.with(|n| n.get()),
        max_freed: MAX_FREED.with(|n| n.get()),
    };
    (out, t)
}

const S: usize = 28; // states per step
const NP: usize = 4; // parameters
const H: f64 = 0.01;

fn var(i: usize) -> Expr {
    Expr::Var(i)
}
fn bin(op: BinOp, a: Expr, b: Expr) -> Expr {
    Expr::Binary(op, Box::new(a), Box::new(b))
}

/// Step `k` of the probe's `shared` shape: five bodies `exp(p_j) * y_j *
/// y_{j+1}`, each reached by several of the step's 28 rows, and the linear
/// part `y[s] - x[k, s]`.
fn step(k: usize, n: usize) -> (Vec<Expr>, Vec<Vec<(usize, f64)>>) {
    let y = |s: usize| var((k + 1) * S + s % S);
    let p = |i: usize| var(n - NP + i % NP);
    let r: Vec<Arc<Expr>> = (0..5)
        .map(|j| {
            let e = bin(BinOp::Mul, Expr::Unary(UnaryOp::Exp, Box::new(p(j))), y(j));
            Arc::new(bin(BinOp::Mul, e, y(j + 1)))
        })
        .collect();
    let cse = |j: usize| Expr::Cse(Arc::clone(&r[j % 5]));
    // One summand per row that reaches two bodies: its form, not a flat
    // tape, is what the builder stores until `finish`.
    let rows = (0..S)
        .map(|s| {
            let d = bin(
                BinOp::Sub,
                cse(s),
                bin(BinOp::Mul, Expr::Const(0.5), cse(s + 1)),
            );
            bin(BinOp::Mul, Expr::Const(-H), bin(BinOp::Mul, d, y(s + 2)))
        })
        .collect();
    let lin = (0..S)
        .map(|s| vec![((k + 1) * S + s, 1.0), (k * S + s, -1.0)])
        .collect();
    (rows, lin)
}

/// `steps` steps added `per_chunk` steps at a time; what `add_rows` and
/// `finish` each allocated and freed in large blocks.
fn build(steps: usize, per_chunk: usize) -> (Tally, Tally, usize) {
    let n = (steps + 1) * S + NP;
    let mut b = NlTnlpBuilder::new(vec![-10.0; n], vec![10.0; n], vec![0.5; n], Vec::new())
        .expect("builder");
    let mut adds = Tally::default();
    for k0 in (0..steps).step_by(per_chunk) {
        let (mut rows, mut lin) = (Vec::new(), Vec::new());
        for k in k0..(k0 + per_chunk).min(steps) {
            let (r, l) = step(k, n);
            rows.extend(r);
            lin.extend(l);
        }
        let m = rows.len();
        let ((), t) = tally(|| {
            b.add_rows(rows, vec![0.0; m], vec![0.0; m], Some(lin), None)
                .expect("add_rows")
        });
        adds.allocs += t.allocs;
        adds.freed += t.freed;
        adds.max_freed = adds.max_freed.max(t.max_freed);
    }
    let objective = Expr::Sum(
        (0..NP)
            .map(|i| bin(BinOp::Mul, var(n - NP + i), var(n - NP + i)))
            .collect(),
    );
    let m = b.m();
    let (tnlp, fin) = tally(|| b.finish(objective, true, 0.0).expect("finish"));
    drop(tnlp);
    (adds, fin, m)
}

#[test]
fn streaming_a_shared_body_model_allocates_no_large_block_per_chunk() {
    // 7000 one-step chunks, 35000 bodies: past 32768, where the replay
    // scratch's two `u32` per body are a large block each.
    let (adds, fin, m) = build(7000, 1);
    eprintln!("m = {m}: add_rows {adds:?}; finish {fin:?}");
    // Growing the builder's own tables allocates O(log m) large blocks per
    // table over the whole build, whatever the chunking: about 70 here on
    // macOS arm64. The per-chunk replay scratch added two per chunk past
    // 32768 bodies: 970 at fe4d6074.
    assert!(
        adds.allocs < 200,
        "add_rows allocated {} large blocks over 7000 one-step chunks",
        adds.allocs
    );
}
