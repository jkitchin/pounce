//! Constraint summands lowered from their trees, so the trees can be freed
//! a chunk at a time and both constraint tapes built afterwards, op for op
//! (gh#1261; design and evidence in `dev-notes/streaming-taping-design.md`).
//!
//! `NlTnlp::build` needs every row's tree alive at once for one reason: the
//! shared-CSE hybrid tape promotes a body when two or more summands across
//! the whole model reach it, and its keep/drop gates are op ratios over every
//! row. Everything after that reads tapes. [`LoweredSummands`] keeps what
//! both tapes are built from, so the promotion and the gates can wait until
//! every chunk is in, and the trees need not.
//!
//! # The form
//!
//! Every `Cse` a summand reaches becomes a **body**, stored once in summand
//! form, and stands in the summand (or in another body) as
//! `SummandOp::Shared(body id)` where the builders reach it:
//!
//! * a **flat tape** replays the summand form, expanding each body the first
//!   time this tape reaches it, which is `build_recursive`'s per-tape `Cse`
//!   memo;
//! * the **hybrid tape** replays the forms in summand order. A promoted body
//!   is expanded into the prelude the first time any summand reaches it
//!   (`build_recursive`'s global memo there) and stands as `Shared(prelude
//!   slot)`. A body that is not promoted is inlined, memoized per summand,
//!   which is what `build_into_summand` does with a `Cse` below the bar.
//!
//! Expanding a body *where it stands* is what makes the replay exact. The
//! prelude cannot be spliced back by DFS or by index order: `x^-n` emits its
//! base before its `Const(1)`, and a body already in the prelude was emitted
//! ahead of the body that reaches it.
//!
//! Every `Cse` is a body, not only the ones a chunk sees twice, so the
//! result does not depend on where the chunks fall: a body reached once in
//! each of two chunks is counted twice and promoted, exactly as one call over
//! every row would.
//!
//! # Promotion
//!
//! `count_cse_appearances` counts a body once per summand that reaches it,
//! transitively, *including* in positions no builder emits: an exponent
//! behind a `Cse`, which `peek_const` reads through, and the base of `x^0`.
//! Those are recorded as **touched** bodies, so the count here is the same
//! number. Missing them would leave a body reached that way in one summand
//! and normally in another unpromoted.
//!
//! # Keys
//!
//! A body is keyed by its `Cse`'s address, with a `Weak` held. The `Weak`
//! keeps the allocation, so the address cannot be reused while the entry
//! exists and a new `Arc` can never be mistaken for a known body; it does not
//! keep the tree. [`LoweredSummands::add_chunk`] forgets entries whose tree is
//! gone, once the map has doubled since the last scan. A forgotten body keeps
//! its id and form, which is all the tapes need.

// Wired into `NlTnlpBuilder` by P2 of the design note.
#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::{Arc, Weak};

use crate::nl_reader::{BinOp, Expr, UnaryOp};
use crate::nl_tape::{
    HybridOpCounts, HybridTape, ScaledExpr, SummandOp, TapeOp, TapeSet, hybrid_supports,
    peek_const, slot,
};

/// See the module docs.
#[derive(Debug)]
pub(crate) struct LoweredSummands {
    /// Every body's form, back to back. `Shared` holds a body id.
    body_ops: Vec<SummandOp>,
    body_off: Vec<usize>,
    body_root: Vec<u32>,
    /// Each body's distinct directly reached bodies, emitted or touched:
    /// what the promotion count walks.
    body_kids: Vec<u32>,
    body_kids_off: Vec<usize>,
    /// `Cse` address → (its `Weak`, body id).
    keys: HashMap<usize, (Weak<Expr>, u32)>,
    /// Entries left by the last [`Self::prune`] that scanned.
    kept: usize,
    /// The form of every summand that reaches a body, back to back.
    ///
    /// Transient: it lives from the first chunk until
    /// [`Self::into_flat_tapes`] has replayed it, and on a model whose
    /// summands reach bodies it is the largest thing the builder holds (80
    /// MiB at 229k rows on `builder_memory_probe.py`'s `shared` shape). How
    /// it grows and goes is therefore chosen for what the allocator keeps
    /// (gh#1356): see [`Self::push_form`] and [`Self::release_forms_from`].
    sum_ops: Vec<SummandOp>,
    /// The flat tape of every summand that reaches no body, back to back:
    /// its form is its flat tape op for op, so it is stored as one, in the
    /// arena that becomes the final `TapeSet` ([`Self::into_flat_tapes`]).
    /// Under the frontend-DAG split that is nearly every summand.
    direct: Vec<TapeOp>,
    /// Summand `i` is `direct[dir_end[i]..dir_end[i + 1]]` when that is
    /// non-empty, else `sum_ops[form_end[i]..form_end[i + 1]]`. No summand
    /// is empty: each has at least its root.
    form_end: Vec<usize>,
    dir_end: Vec<usize>,
    /// Each form's root slot. A flat tape's root is its last op.
    sum_root: Vec<u32>,
    /// `(summand, body)` for each body a summand touches without emitting,
    /// in summand order. Almost always empty.
    sum_touched: Vec<(u32, u32)>,
    /// Whether every chunk so far is one the hybrid tape accepts
    /// (`hybrid_supports`). Once not, the model gets flat tapes only.
    hybrid_ok: bool,
}

impl Default for LoweredSummands {
    fn default() -> Self {
        LoweredSummands {
            body_ops: Vec::new(),
            body_off: vec![0],
            body_root: Vec::new(),
            body_kids: Vec::new(),
            body_kids_off: vec![0],
            keys: HashMap::new(),
            kept: 0,
            sum_ops: Vec::new(),
            direct: Vec::new(),
            form_end: vec![0],
            dir_end: vec![0],
            sum_root: Vec::new(),
            sum_touched: Vec::new(),
            hybrid_ok: true,
        }
    }
}

/// Growth factor of the summand form store (`LoweredSummands::push_form`).
const FORM_GROWTH: usize = 4;

/// How much of the summand form store `into_flat_tapes` lets go dead before
/// giving it back (`LoweredSummands::release_forms_from`).
const FORM_RELEASE_BYTES: usize = 1 << 20;

/// Scratch for one form being lowered: the `Cse` memo (address → slot) and
/// the distinct bodies it reached, emitted or touched.
#[derive(Default)]
struct FormScratch {
    memo: HashMap<usize, usize>,
    kids: Vec<u32>,
    touched: Vec<u32>,
}

impl FormScratch {
    fn clear(&mut self) {
        self.memo.clear();
        self.kids.clear();
        self.touched.clear();
    }
}

/// Where expanded ops go: a `Vec`, or a counter for the op counts the gates
/// read without building anything.
trait Sink<T> {
    fn put(&mut self, t: T) -> u32;
}

impl<T> Sink<T> for Vec<T> {
    fn put(&mut self, t: T) -> u32 {
        self.push(t);
        slot(self.len() - 1)
    }
}

#[derive(Default)]
struct Count(usize);

impl<T> Sink<T> for Count {
    fn put(&mut self, _: T) -> u32 {
        self.0 += 1;
        slot(self.0 - 1)
    }
}

/// Scratch for replaying forms: the slot map of each form on the stack, and
/// a per-output body memo, reset by bumping `epoch`.
#[derive(Default)]
pub(crate) struct Replay {
    map: Vec<u32>,
    stamp: Vec<u32>,
    slot: Vec<u32>,
    epoch: u32,
}

impl Replay {
    fn start(&mut self, n_bodies: usize) {
        if self.stamp.len() < n_bodies {
            self.stamp.resize(n_bodies, 0);
            self.slot.resize(n_bodies, 0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamp.iter_mut().for_each(|s| *s = 0);
            self.epoch = 1;
        }
        debug_assert!(self.map.is_empty());
    }

    fn get(&self, b: usize) -> Option<u32> {
        (self.stamp[b] == self.epoch).then(|| self.slot[b])
    }

    fn set(&mut self, b: usize, s: u32) {
        self.stamp[b] = self.epoch;
        self.slot[b] = s;
    }
}

impl LoweredSummands {
    pub(crate) fn n_summands(&self) -> usize {
        self.sum_root.len()
    }

    pub(crate) fn n_bodies(&self) -> usize {
        self.body_root.len()
    }

    /// Whether every chunk is one the hybrid tape accepts.
    pub(crate) fn hybrid_supported(&self) -> bool {
        self.hybrid_ok
    }

    /// Ops held: `(summands, bodies)`, the summands' as flat tapes or forms.
    pub(crate) fn held_ops(&self) -> (usize, usize) {
        (self.sum_ops.len() + self.direct.len(), self.body_ops.len())
    }

    /// Summand `i` as stored.
    fn view(&self, i: usize) -> View<'_> {
        let (a, b) = (self.dir_end[i], self.dir_end[i + 1]);
        if b > a {
            View::Flat(&self.direct[a..b])
        } else {
            View::Form(
                &self.sum_ops[self.form_end[i]..self.form_end[i + 1]],
                self.sum_root[i] as usize,
            )
        }
    }

    /// Lower the next chunk's summands, in the order the model lists them.
    /// The trees may be dropped as soon as this returns.
    ///
    /// Panics on an AMPL external function call, which no frontend-built
    /// problem has (`NlProblem::from_expressions` refuses one).
    pub(crate) fn add_chunk(&mut self, roots: &[ScaledExpr<'_>]) {
        self.prune();
        self.hybrid_ok &= hybrid_supports(roots.iter().map(|s| s.expr));
        let mut ops: Vec<SummandOp> = Vec::new();
        let mut sc = FormScratch::default();
        for &s in roots {
            ops.clear();
            sc.clear();
            let root = self.lower_scaled(s, &mut ops, &mut sc);
            let i = slot(self.n_summands());
            if ops.iter().any(|op| matches!(op, SummandOp::Shared(_))) {
                self.push_form(&mut ops);
            } else {
                debug_assert_eq!(root, ops.len() - 1, "a flat tape's root is its last op");
                self.direct.extend(ops.drain(..).map(|op| match op {
                    SummandOp::Local(t) => t,
                    SummandOp::Shared(_) => unreachable!("checked above"),
                }));
            }
            self.form_end.push(self.sum_ops.len());
            self.dir_end.push(self.direct.len());
            self.sum_root.push(slot(root));
            self.sum_touched.extend(sc.touched.iter().map(|&b| (i, b)));
        }
    }

    /// Append one summand's form to `sum_ops`, moving `ops` out.
    ///
    /// `sum_ops` grows by [`FORM_GROWTH`], not `Vec`'s doubling. Each
    /// growth that moves the store frees the old block, and over a build
    /// those blocks add up to `1 / (FORM_GROWTH - 1)` of the final store:
    /// all of it when doubling. On macOS a freed large block stays resident
    /// for reuse, nothing later asks for one that size, and the process kept
    /// them: about 300-400 B/row above the tree-keeping builder with the
    /// release below, measured (gh#1356). The capacity that is never written
    /// costs address space, not memory, and goes back when the store is
    /// released.
    fn push_form(&mut self, ops: &mut Vec<SummandOp>) {
        let free = self.sum_ops.capacity() - self.sum_ops.len();
        if free < ops.len() {
            let more = ops.len().max((FORM_GROWTH - 1) * self.sum_ops.capacity());
            self.sum_ops.reserve_exact(more);
        }
        self.sum_ops.append(ops);
    }

    /// Give back the forms from offset `keep` on, which will not be read
    /// again, once they make up at least [`FORM_RELEASE_BYTES`] (or the
    /// store is empty). Shrinking a large block in place returns its tail
    /// pages to the system at once, where freeing the whole block after the
    /// replay handed 80 MiB to an allocator that keeps it (gh#1356).
    fn release_forms_from(&mut self, keep: usize) {
        let dead = self.sum_ops.capacity() - keep;
        if dead * std::mem::size_of::<SummandOp>() >= FORM_RELEASE_BYTES || keep == 0 {
            self.sum_ops.truncate(keep);
            self.sum_ops.shrink_to_fit();
        }
    }

    /// Forget every key whose tree is gone; no later chunk can reach it, and
    /// its `Weak` is holding that allocation. Scans only once the map has
    /// doubled since the last scan, so a caller adding a row at a time pays
    /// amortized `O(1)` per entry.
    fn prune(&mut self) {
        if self.keys.len() < 2 * self.kept.max(32) {
            return;
        }
        self.keys.retain(|_, (w, _)| w.strong_count() > 0);
        self.kept = self.keys.len();
    }

    /// The `ScaledExpr` wrapper, as `Tape::build_scaled_into` and
    /// `build_scaled_summand` emit it.
    fn lower_scaled(
        &mut self,
        s: ScaledExpr<'_>,
        ops: &mut Vec<SummandOp>,
        sc: &mut FormScratch,
    ) -> usize {
        if s.factor == 1.0 {
            self.lower(s.expr, ops, sc)
        } else if s.factor == -1.0 {
            let v = self.lower(s.expr, ops, sc);
            push(ops, TapeOp::Neg(slot(v)))
        } else {
            let c = push(ops, TapeOp::Const(s.factor));
            let v = self.lower(s.expr, ops, sc);
            push(ops, TapeOp::Mul(slot(c), slot(v)))
        }
    }

    /// The body id of `body`, lowering it on first sight.
    fn body(&mut self, body: &Arc<Expr>) -> u32 {
        let key = Arc::as_ptr(body) as usize;
        if let Some((_, id)) = self.keys.get(&key) {
            return *id;
        }
        let mut ops: Vec<SummandOp> = Vec::new();
        let mut sc = FormScratch::default();
        let root = self.lower(body, &mut ops, &mut sc);
        let id = slot(self.n_bodies());
        self.body_ops.extend(ops);
        self.body_off.push(self.body_ops.len());
        self.body_root.push(slot(root));
        self.body_kids.extend(sc.kids.iter().chain(&sc.touched));
        self.body_kids_off.push(self.body_kids.len());
        self.keys.insert(key, (Arc::downgrade(body), id));
        id
    }

    /// Record every `Cse` in `e`, a subtree no builder emits, as touched.
    /// `count_cse_appearances` walks it all the same.
    fn touch(&mut self, e: &Expr, sc: &mut FormScratch) {
        match e {
            Expr::Const(_) | Expr::Var(_) => {}
            Expr::Cse(body) => {
                // Repeats are harmless: the promotion walk stamps bodies.
                let id = self.body(body);
                sc.touched.push(id);
            }
            Expr::Binary(_, a, b) | Expr::Compare(_, a, b) | Expr::And(a, b) | Expr::Or(a, b) => {
                self.touch(a, sc);
                self.touch(b, sc);
            }
            Expr::Unary(_, a) | Expr::Not(a) => self.touch(a, sc),
            Expr::Sum(args) | Expr::MinList(args) | Expr::MaxList(args) => {
                for a in args {
                    self.touch(a, sc);
                }
            }
            Expr::Cond { cond, then_, else_ } => {
                self.touch(cond, sc);
                self.touch(then_, sc);
                self.touch(else_, sc);
            }
            Expr::Funcall { .. } => panic!("{FUNCALL}"),
        }
    }

    /// `build_recursive` into `ops`, every `Cse` standing as `Shared(body)`.
    fn lower(&mut self, expr: &Expr, ops: &mut Vec<SummandOp>, sc: &mut FormScratch) -> usize {
        match expr {
            Expr::Const(c) => push(ops, TapeOp::Const(*c)),
            Expr::Var(j) => push(ops, TapeOp::Var(slot(*j))),
            Expr::Binary(op, a, b) => {
                if let BinOp::Pow = op {
                    if let Some(c) = peek_const(b) {
                        if let Some(i) = self.lower_const_pow(a, c, ops, sc) {
                            // The exponent is read, never emitted.
                            self.touch(b, sc);
                            return i;
                        }
                    }
                }
                let l = self.lower(a, ops, sc);
                let r = self.lower(b, ops, sc);
                push(ops, binary_op(op, l, r))
            }
            Expr::Unary(op, a) => {
                let v = self.lower(a, ops, sc);
                push(ops, unary_op(op, v))
            }
            Expr::Sum(args) => {
                if args.is_empty() {
                    return push(ops, TapeOp::Const(0.0));
                }
                let mut acc = self.lower(&args[0], ops, sc);
                for a in &args[1..] {
                    let next = self.lower(a, ops, sc);
                    acc = push(ops, TapeOp::Add(slot(acc), slot(next)));
                }
                acc
            }
            Expr::MinList(args) | Expr::MaxList(args) => {
                let is_min = matches!(expr, Expr::MinList(_));
                if args.is_empty() {
                    return push(ops, TapeOp::Const(0.0));
                }
                let mut acc = self.lower(&args[0], ops, sc);
                for a in &args[1..] {
                    let next = self.lower(a, ops, sc);
                    let (x, y) = (slot(acc), slot(next));
                    acc = push(
                        ops,
                        if is_min {
                            TapeOp::Min(x, y)
                        } else {
                            TapeOp::Max(x, y)
                        },
                    );
                }
                acc
            }
            Expr::Cse(body) => {
                let key = Arc::as_ptr(body) as usize;
                if let Some(&i) = sc.memo.get(&key) {
                    return i;
                }
                // Once per form: the memo above returns before this on a
                // repeat.
                let id = self.body(body);
                sc.kids.push(id);
                ops.push(SummandOp::Shared(id as usize));
                let i = ops.len() - 1;
                sc.memo.insert(key, i);
                i
            }
            Expr::Compare(op, a, b) => {
                let l = self.lower(a, ops, sc);
                let r = self.lower(b, ops, sc);
                push(ops, TapeOp::Cmp(*op, slot(l), slot(r)))
            }
            Expr::And(a, b) => {
                let l = self.lower(a, ops, sc);
                let r = self.lower(b, ops, sc);
                push(ops, TapeOp::And(slot(l), slot(r)))
            }
            Expr::Or(a, b) => {
                let l = self.lower(a, ops, sc);
                let r = self.lower(b, ops, sc);
                push(ops, TapeOp::Or(slot(l), slot(r)))
            }
            Expr::Not(a) => {
                let v = self.lower(a, ops, sc);
                push(ops, TapeOp::Not(slot(v)))
            }
            Expr::Cond { cond, then_, else_ } => {
                let c = self.lower(cond, ops, sc);
                let t = self.lower(then_, ops, sc);
                let e = self.lower(else_, ops, sc);
                push(ops, TapeOp::Select(slot(c), slot(t), slot(e)))
            }
            Expr::Funcall { .. } => panic!("{FUNCALL}"),
        }
    }

    /// `try_emit_const_pow`, op for op. A base it does not emit (`x^0`) is
    /// touched.
    fn lower_const_pow(
        &mut self,
        base: &Expr,
        c: f64,
        ops: &mut Vec<SummandOp>,
        sc: &mut FormScratch,
    ) -> Option<usize> {
        if c == 0.0 {
            self.touch(base, sc);
            return Some(push(ops, TapeOp::Const(1.0)));
        }
        if c == 1.0 {
            return Some(self.lower(base, ops, sc));
        }
        if c == 0.5 {
            let b = self.lower(base, ops, sc);
            return Some(push(ops, TapeOp::Sqrt(slot(b))));
        }
        if c.is_finite() && c.fract() == 0.0 && c.abs() <= 8.0 {
            let b = self.lower(base, ops, sc);
            let pos = int_pow(b, c.abs() as u32, ops);
            if c < 0.0 {
                let one = push(ops, TapeOp::Const(1.0));
                return Some(push(ops, TapeOp::Div(slot(one), slot(pos))));
            }
            return Some(pos);
        }
        None
    }

    fn body_form(&self, b: usize) -> &[SummandOp] {
        &self.body_ops[self.body_off[b]..self.body_off[b + 1]]
    }

    /// Replay `form` into `out`, expanding each body not yet in this
    /// output's memo where it stands. Returns `root`'s slot.
    fn expand<S: Sink<TapeOp>>(
        &self,
        form: &[SummandOp],
        root: usize,
        out: &mut S,
        rp: &mut Replay,
    ) -> u32 {
        let base = rp.map.len();
        for op in form {
            let s = match op {
                SummandOp::Local(t) => out.put(remap(t, &rp.map[base..])),
                SummandOp::Shared(b) => self.expand_body(*b, out, rp),
            };
            rp.map.push(s);
        }
        let r = rp.map[base + root];
        rp.map.truncate(base);
        r
    }

    fn expand_body<S: Sink<TapeOp>>(&self, b: usize, out: &mut S, rp: &mut Replay) -> u32 {
        if let Some(s) = rp.get(b) {
            return s;
        }
        let s = self.expand(self.body_form(b), self.body_root[b] as usize, out, rp);
        rp.set(b, s);
        s
    }

    /// Summand `i`'s flat tape into `out` (cleared first): what
    /// `Tape::build_scaled_into` builds from its tree.
    pub(crate) fn flat_tape_into(&self, i: usize, out: &mut Vec<TapeOp>, rp: &mut Replay) {
        out.clear();
        match self.view(i) {
            View::Flat(ops) => out.extend_from_slice(ops),
            View::Form(form, root) => {
                rp.start(self.n_bodies());
                self.expand(form, root, out, rp);
            }
        }
    }

    /// The length of summand `i`'s flat tape, without building it.
    fn flat_len(&self, i: usize, rp: &mut Replay) -> usize {
        match self.view(i) {
            View::Flat(ops) => ops.len(),
            View::Form(form, root) => {
                let mut n = Count::default();
                rp.start(self.n_bodies());
                self.expand(form, root, &mut n, rp);
                n.0
            }
        }
    }

    /// Every summand's flat tape, in one `TapeSet` whose row `k` is summands
    /// `row_start[k]..row_start[k + 1]`: what `NlTnlp::build` pushes tape by
    /// tape from the trees.
    ///
    /// Built in place over the flat-tape arena, which already holds every
    /// summand that reaches no body. The arena is grown once to the final
    /// length, and the tapes are moved to their final places from the last
    /// one back, each form summand expanded into its gap on the way. Every
    /// tape's final start is at or after its start in the arena, so walking
    /// backwards never overwrites one not yet moved. The flat tapes are
    /// therefore never held twice.
    pub(crate) fn into_flat_tapes(mut self, row_start: &[usize]) -> TapeSet {
        let n = self.n_summands();
        assert_eq!(
            row_start.last().copied(),
            Some(n),
            "row_start must end at n_summands"
        );
        let mut rp = Replay::default();
        let lens: Vec<usize> = (0..n).map(|i| self.flat_len(i, &mut rp)).collect();
        let total: usize = lens.iter().sum();
        let mut ops = std::mem::take(&mut self.direct);
        ops.resize(total, TapeOp::Const(0.0));
        let mut scratch: Vec<TapeOp> = Vec::new();
        let mut end = total;
        for i in (0..n).rev() {
            let start = end - lens[i];
            let (a, b) = (self.dir_end[i], self.dir_end[i + 1]);
            if b > a {
                debug_assert!(a <= start);
                // A backwards move by swaps: `TapeOp` is not `Copy`.
                for k in (0..b - a).rev() {
                    ops.swap(a + k, start + k);
                }
            } else {
                let form = &self.sum_ops[self.form_end[i]..self.form_end[i + 1]];
                scratch.clear();
                rp.start(self.n_bodies());
                self.expand(form, self.sum_root[i] as usize, &mut scratch, &mut rp);
                for (k, op) in scratch.drain(..).enumerate() {
                    ops[start + k] = op;
                }
                // Summands `i..` are laid out: their forms go back now, a
                // step at a time, not all at once once the arena is full.
                self.release_forms_from(self.form_end[i]);
            }
            end = start;
        }
        debug_assert_eq!(self.sum_ops.capacity(), 0, "every form was released");
        debug_assert_eq!(end, 0);
        // `direct` grew a chunk at a time, so its capacity can be up to
        // twice what the tapes hold; the one-call build's arena is exact.
        ops.shrink_to_fit();
        let mut tape_off: Vec<u32> = Vec::with_capacity(n + 1);
        let mut at = 0usize;
        tape_off.push(0);
        for l in &lens {
            at += l;
            tape_off.push(slot(at));
        }
        let row_off: Vec<u32> = row_start.iter().map(|&r| slot(r)).collect();
        TapeSet::from_parts(ops, tape_off, row_off)
    }

    /// Which bodies the hybrid tape promotes: those two or more summands
    /// reach, emitted or touched, transitively through bodies, as
    /// `count_cse_appearances` counts over every root.
    pub(crate) fn promoted(&self) -> Vec<bool> {
        let nb = self.n_bodies();
        let mut count = vec![0u32; nb];
        let mut stamp = vec![u32::MAX; nb];
        let mut stack: Vec<u32> = Vec::new();
        let mut t = 0usize;
        for i in 0..self.n_summands() {
            let mark = slot(i);
            if let View::Form(form, _) = self.view(i) {
                for op in form {
                    if let SummandOp::Shared(b) = op {
                        stack.push(slot(*b));
                    }
                }
            }
            while t < self.sum_touched.len() && self.sum_touched[t].0 == mark {
                stack.push(self.sum_touched[t].1);
                t += 1;
            }
            while let Some(b) = stack.pop() {
                let b = b as usize;
                if stamp[b] == mark {
                    continue;
                }
                stamp[b] = mark;
                count[b] += 1;
                stack.extend_from_slice(
                    &self.body_kids[self.body_kids_off[b]..self.body_kids_off[b + 1]],
                );
            }
        }
        count.into_iter().map(|c| c >= 2).collect()
    }

    /// Inline summand-form replay for the hybrid tape: a promoted body goes
    /// to the prelude once and stands as `Shared(prelude slot)`, any other is
    /// inlined, each memoized for this summand.
    #[allow(clippy::too_many_arguments)]
    fn hybrid_form<L: Sink<SummandOp>, P: Sink<TapeOp>>(
        &self,
        form: &[SummandOp],
        root: usize,
        promoted: &[bool],
        local: &mut L,
        lrp: &mut Replay,
        prelude: &mut P,
        prp: &mut Replay,
    ) -> u32 {
        let base = lrp.map.len();
        for op in form {
            let s = match op {
                SummandOp::Local(t) => local.put(SummandOp::Local(remap(t, &lrp.map[base..]))),
                SummandOp::Shared(b) => match lrp.get(*b) {
                    Some(s) => s,
                    None => {
                        let s = if promoted[*b] {
                            let p = self.expand_body(*b, prelude, prp);
                            local.put(SummandOp::Shared(p as usize))
                        } else {
                            self.hybrid_form(
                                self.body_form(*b),
                                self.body_root[*b] as usize,
                                promoted,
                                local,
                                lrp,
                                prelude,
                                prp,
                            )
                        };
                        lrp.set(*b, s);
                        s
                    }
                },
            };
            lrp.map.push(s);
        }
        let r = lrp.map[base + root];
        lrp.map.truncate(base);
        r
    }

    /// The op counts the hybrid gates read, without building either tape:
    /// what `HybridTape::op_counts` reports over the same summands.
    pub(crate) fn op_counts(&self, promoted: &[bool]) -> HybridOpCounts {
        let nb = self.n_bodies();
        let (mut lrp, mut prp, mut frp) = (Replay::default(), Replay::default(), Replay::default());
        prp.start(nb);
        let mut prelude = Count::default();
        let (mut flat, mut local) = (0usize, 0usize);
        for i in 0..self.n_summands() {
            let (form, root) = match self.view(i) {
                // A flat tape is its own hybrid summand, op for op.
                View::Flat(ops) => {
                    flat += ops.len();
                    local += ops.len();
                    continue;
                }
                View::Form(form, root) => (form, root),
            };
            let mut f = Count::default();
            frp.start(nb);
            self.expand(form, root, &mut f, &mut frp);
            flat += f.0;
            let mut l = Count::default();
            lrp.start(nb);
            self.hybrid_form(
                form,
                root,
                promoted,
                &mut l,
                &mut lrp,
                &mut prelude,
                &mut prp,
            );
            local += l.0;
        }
        HybridOpCounts {
            flat,
            prelude: prelude.0,
            local,
        }
    }

    /// The hybrid tape `HybridTape::build_multi_scaled` builds from the same
    /// summands' trees. Panics unless [`Self::hybrid_supported`].
    pub(crate) fn hybrid_tape(&self, promoted: &[bool]) -> HybridTape {
        assert!(
            self.hybrid_ok,
            "LoweredSummands::hybrid_tape: a chunk holds an opcode the hybrid tape refuses"
        );
        let nb = self.n_bodies();
        let (mut lrp, mut prp) = (Replay::default(), Replay::default());
        prp.start(nb);
        let mut prelude: Vec<TapeOp> = Vec::new();
        let mut parts = Vec::with_capacity(self.n_summands());
        for i in 0..self.n_summands() {
            let (form, root) = match self.view(i) {
                View::Flat(ops) => {
                    let local = ops.iter().map(|t| SummandOp::Local(t.clone())).collect();
                    parts.push((local, ops.len() - 1));
                    continue;
                }
                View::Form(form, root) => (form, root),
            };
            let mut local: Vec<SummandOp> = Vec::new();
            lrp.start(nb);
            let root = self.hybrid_form(
                form,
                root,
                promoted,
                &mut local,
                &mut lrp,
                &mut prelude,
                &mut prp,
            );
            parts.push((local, root as usize));
        }
        HybridTape::from_parts(prelude, parts)
    }
}

/// A summand as [`LoweredSummands`] stores it.
enum View<'a> {
    /// Its flat tape: it reaches no body.
    Flat(&'a [TapeOp]),
    /// Its form and root slot.
    Form(&'a [SummandOp], usize),
}

const FUNCALL: &str = "LoweredSummands: AMPL external function calls cannot be lowered \
                       (a frontend-built problem never holds one)";

fn push(ops: &mut Vec<SummandOp>, op: TapeOp) -> usize {
    ops.push(SummandOp::Local(op));
    ops.len() - 1
}

/// `emit_int_pow`, op for op.
fn int_pow(base: usize, n: u32, ops: &mut Vec<SummandOp>) -> usize {
    if n <= 1 {
        return base;
    }
    let half = int_pow(base, n / 2, ops);
    let squared = push(ops, TapeOp::Mul(slot(half), slot(half)));
    if n % 2 == 1 {
        push(ops, TapeOp::Mul(slot(squared), slot(base)))
    } else {
        squared
    }
}

/// `op` with each operand slot `o` replaced by `map[o]`.
fn remap(op: &TapeOp, map: &[u32]) -> TapeOp {
    let m = |a: &u32| map[*a as usize];
    match op {
        TapeOp::Const(_) | TapeOp::Var(_) => op.clone(),
        TapeOp::Add(a, b) => TapeOp::Add(m(a), m(b)),
        TapeOp::Sub(a, b) => TapeOp::Sub(m(a), m(b)),
        TapeOp::Mul(a, b) => TapeOp::Mul(m(a), m(b)),
        TapeOp::Div(a, b) => TapeOp::Div(m(a), m(b)),
        TapeOp::Pow(a, b) => TapeOp::Pow(m(a), m(b)),
        TapeOp::Atan2(a, b) => TapeOp::Atan2(m(a), m(b)),
        TapeOp::CEntropy(a, b) => TapeOp::CEntropy(m(a), m(b)),
        TapeOp::Min(a, b) => TapeOp::Min(m(a), m(b)),
        TapeOp::Max(a, b) => TapeOp::Max(m(a), m(b)),
        TapeOp::Cmp(c, a, b) => TapeOp::Cmp(*c, m(a), m(b)),
        TapeOp::And(a, b) => TapeOp::And(m(a), m(b)),
        TapeOp::Or(a, b) => TapeOp::Or(m(a), m(b)),
        TapeOp::Not(a) => TapeOp::Not(m(a)),
        TapeOp::Select(c, t, e) => TapeOp::Select(m(c), m(t), m(e)),
        TapeOp::Neg(a) => TapeOp::Neg(m(a)),
        TapeOp::Abs(a) => TapeOp::Abs(m(a)),
        TapeOp::Sqrt(a) => TapeOp::Sqrt(m(a)),
        TapeOp::Exp(a) => TapeOp::Exp(m(a)),
        TapeOp::Log(a) => TapeOp::Log(m(a)),
        TapeOp::Log10(a) => TapeOp::Log10(m(a)),
        TapeOp::Sin(a) => TapeOp::Sin(m(a)),
        TapeOp::Cos(a) => TapeOp::Cos(m(a)),
        TapeOp::Tan(a) => TapeOp::Tan(m(a)),
        TapeOp::Atan(a) => TapeOp::Atan(m(a)),
        TapeOp::Acos(a) => TapeOp::Acos(m(a)),
        TapeOp::Sinh(a) => TapeOp::Sinh(m(a)),
        TapeOp::Cosh(a) => TapeOp::Cosh(m(a)),
        TapeOp::Tanh(a) => TapeOp::Tanh(m(a)),
        TapeOp::Asin(a) => TapeOp::Asin(m(a)),
        TapeOp::Acosh(a) => TapeOp::Acosh(m(a)),
        TapeOp::Asinh(a) => TapeOp::Asinh(m(a)),
        TapeOp::Atanh(a) => TapeOp::Atanh(m(a)),
        TapeOp::Erf(a) => TapeOp::Erf(m(a)),
        TapeOp::XLogX(a) => TapeOp::XLogX(m(a)),
        TapeOp::Funcall(_) => unreachable!("{FUNCALL}"),
    }
}

fn binary_op(op: &BinOp, l: usize, r: usize) -> TapeOp {
    let (l, r) = (slot(l), slot(r));
    match op {
        BinOp::Add => TapeOp::Add(l, r),
        BinOp::Sub => TapeOp::Sub(l, r),
        BinOp::Mul => TapeOp::Mul(l, r),
        BinOp::Div => TapeOp::Div(l, r),
        BinOp::Pow => TapeOp::Pow(l, r),
        BinOp::Atan2 => TapeOp::Atan2(l, r),
        BinOp::CEntropy => TapeOp::CEntropy(l, r),
    }
}

fn unary_op(op: &UnaryOp, v: usize) -> TapeOp {
    let v = slot(v);
    match op {
        UnaryOp::Neg => TapeOp::Neg(v),
        UnaryOp::Sqrt => TapeOp::Sqrt(v),
        UnaryOp::Log => TapeOp::Log(v),
        UnaryOp::Log10 => TapeOp::Log10(v),
        UnaryOp::Exp => TapeOp::Exp(v),
        UnaryOp::Abs => TapeOp::Abs(v),
        UnaryOp::Sin => TapeOp::Sin(v),
        UnaryOp::Cos => TapeOp::Cos(v),
        UnaryOp::Tan => TapeOp::Tan(v),
        UnaryOp::Atan => TapeOp::Atan(v),
        UnaryOp::Acos => TapeOp::Acos(v),
        UnaryOp::Sinh => TapeOp::Sinh(v),
        UnaryOp::Cosh => TapeOp::Cosh(v),
        UnaryOp::Tanh => TapeOp::Tanh(v),
        UnaryOp::Asin => TapeOp::Asin(v),
        UnaryOp::Acosh => TapeOp::Acosh(v),
        UnaryOp::Asinh => TapeOp::Asinh(v),
        UnaryOp::Atanh => TapeOp::Atanh(v),
        UnaryOp::Erf => TapeOp::Erf(v),
        UnaryOp::XLogX => TapeOp::XLogX(v),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::nl_reader::{read_nl_file, split_body};
    use crate::nl_tape::Tape;
    use std::collections::HashSet;
    use std::path::Path;

    fn dbg<T: std::fmt::Debug>(t: &T) -> String {
        format!("{t:?}")
    }
    pub(crate) fn v(i: usize) -> Expr {
        Expr::Var(i)
    }
    pub(crate) fn c(x: f64) -> Expr {
        Expr::Const(x)
    }
    pub(crate) fn bin(op: BinOp, a: Expr, b: Expr) -> Expr {
        Expr::Binary(op, Box::new(a), Box::new(b))
    }
    pub(crate) fn cse(e: Expr) -> Expr {
        Expr::Cse(Arc::new(e))
    }

    fn lower_chunks(chunks: &[&[ScaledExpr<'_>]]) -> LoweredSummands {
        let mut low = LoweredSummands::default();
        for ch in chunks {
            low.add_chunk(ch);
        }
        low
    }

    /// Hold `low` to the tree builders over `reference`, the same summands
    /// with their trees alive. Returns the number of promoted bodies.
    fn check(low: &LoweredSummands, reference: &[ScaledExpr<'_>], what: &str) -> usize {
        let resolver = crate::nl_external::ExternalResolver::default();
        assert_eq!(low.n_summands(), reference.len(), "{what}");
        let mut rp = Replay::default();
        let mut got = Vec::new();
        for (i, s) in reference.iter().enumerate() {
            low.flat_tape_into(i, &mut got, &mut rp);
            let want = Tape::build_scaled(*s, &resolver).ops;
            assert_eq!(dbg(&got), dbg(&want), "{what}: flat tape of summand {i}");
        }
        let supported = hybrid_supports(reference.iter().map(|s| s.expr));
        assert_eq!(low.hybrid_supported(), supported, "{what}: hybrid support");
        if !supported {
            return 0;
        }
        let promoted = low.promoted();
        let want = HybridTape::op_counts(reference);
        let counts = low.op_counts(&promoted);
        assert_eq!(
            (counts.flat, counts.prelude, counts.local),
            (want.flat, want.prelude, want.local),
            "{what}: op counts"
        );
        let hy = low.hybrid_tape(&promoted);
        let want = HybridTape::build_multi_scaled(reference);
        assert_eq!(
            dbg(&hy.prelude),
            dbg(&want.prelude),
            "{what}: hybrid prelude"
        );
        assert_eq!(hy.summands.len(), want.summands.len(), "{what}");
        for (i, (a, b)) in hy.summands.iter().zip(&want.summands).enumerate() {
            assert_eq!(dbg(a), dbg(b), "{what}: hybrid summand {i}");
        }
        promoted.iter().filter(|&&p| p).count()
    }

    /// `into_flat_tapes` against the `TapeSet` `NlTnlp::build` pushes tape by
    /// tape, over rows of two summands each after one empty row.
    fn check_tapes(low: LoweredSummands, reference: &[ScaledExpr<'_>], what: &str) {
        let resolver = crate::nl_external::ExternalResolver::default();
        let n = reference.len();
        let mut row_start = vec![0, 0];
        while *row_start.last().unwrap() < n {
            row_start.push((row_start.last().unwrap() + 2).min(n));
        }
        let mut want = TapeSet::default();
        for w in row_start.windows(2) {
            for s in &reference[w[0]..w[1]] {
                want.push_tape(&Tape::build_scaled(*s, &resolver).ops);
            }
            want.end_row();
        }
        let got = low.into_flat_tapes(&row_start);
        assert_eq!(dbg(&got), dbg(&want), "{what}: TapeSet");
    }

    /// `check` with the summands in one chunk, one per summand, and cut at
    /// every third: where the chunks fall must not matter.
    fn check_chunkings(roots: &[ScaledExpr<'_>], what: &str) -> usize {
        let one = check(
            &lower_chunks(&[roots]),
            roots,
            &format!("{what}, one chunk"),
        );
        let singles: Vec<&[ScaledExpr<'_>]> = roots.chunks(1).collect();
        let each = check(
            &lower_chunks(&singles),
            roots,
            &format!("{what}, per summand"),
        );
        let thirds: Vec<&[ScaledExpr<'_>]> = roots.chunks(3).collect();
        let third = check(&lower_chunks(&thirds), roots, &format!("{what}, by three"));
        check_tapes(lower_chunks(&[roots]), roots, &format!("{what}, one chunk"));
        check_tapes(
            lower_chunks(&singles),
            roots,
            &format!("{what}, per summand"),
        );
        check_tapes(lower_chunks(&thirds), roots, &format!("{what}, by three"));
        assert_eq!(
            (one, one),
            (each, third),
            "{what}: promotions moved with the chunks"
        );
        one
    }

    fn split_all(rows: &[Expr], dag: bool) -> Vec<ScaledExpr<'_>> {
        let mut roots = Vec::new();
        for r in rows {
            split_body(r, dag, &mut roots);
        }
        roots
    }

    /// The two orders a splice gets wrong: `x^-n` (base before `Const(1)`)
    /// and a body reached inside another after it reached the prelude.
    #[test]
    fn replays_both_builders_on_the_orders_a_splice_breaks() {
        let inner = cse(bin(BinOp::Mul, v(0), bin(BinOp::Add, v(1), c(2.0))));
        let outer = cse(bin(
            BinOp::Add,
            bin(BinOp::Pow, v(2), c(-3.0)),
            bin(BinOp::Pow, inner.clone(), c(-2.0)),
        ));
        let solo = cse(Expr::Unary(UnaryOp::Log, Box::new(v(4))));
        let rows = [
            bin(
                BinOp::Add,
                bin(BinOp::Mul, c(3.0), inner.clone()),
                outer.clone(),
            ),
            Expr::Sum(vec![
                outer.clone(),
                bin(BinOp::Pow, outer.clone(), c(0.5)),
                Expr::Unary(UnaryOp::Exp, Box::new(inner.clone())),
            ]),
            bin(BinOp::Sub, bin(BinOp::Pow, inner.clone(), c(7.0)), v(3)),
            // A body reached twice in one summand only: inlined, memoized.
            bin(BinOp::Mul, solo.clone(), solo),
        ];
        for dag in [false, true] {
            let roots = split_all(&rows, dag);
            let p = check_chunkings(&roots, &format!("synthetic, frontend_dag={dag}"));
            assert!(p > 0, "the fixture must promote a body");
        }
    }

    /// A body reached only where no builder emits it (an exponent behind a
    /// `Cse`, the base of `x^0`) in one summand and normally in another is
    /// promoted by one call over every row. Counting emitted bodies alone
    /// would not promote it.
    #[test]
    fn a_body_only_touched_in_one_summand_still_counts() {
        let two = cse(c(2.0));
        let base = cse(bin(BinOp::Add, v(0), v(1)));
        let rows = [
            Expr::Sum(vec![
                bin(BinOp::Pow, v(2), two.clone()),
                bin(BinOp::Pow, base.clone(), c(0.0)),
            ]),
            Expr::Sum(vec![
                bin(BinOp::Mul, two.clone(), v(3)),
                Expr::Unary(UnaryOp::Exp, Box::new(base.clone())),
            ]),
        ];
        let roots = split_all(&rows, false);
        // Each body is emitted by exactly one summand and touched by another.
        let p = check_chunkings(&roots, "touched");
        assert_eq!(p, 2, "both touched bodies must be promoted");
    }

    /// Every `.nl` fixture, both summand splits. Measured: none promotes a
    /// body, so this reaches the no-sharing branch only; the promoting
    /// branch is the synthetic and random tests' (CLAUDE.md, "A test is only
    /// evidence about the branch it reaches"). Some hold opcodes the hybrid
    /// tape refuses, which reach the flat-only branch.
    #[test]
    fn replays_both_builders_on_every_fixture() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../pounce-cli/tests/fixtures");
        let mut files: Vec<_> = std::fs::read_dir(&dir)
            .expect("fixture dir")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "nl"))
            .collect();
        files.sort();
        let (mut checked, mut flat_only) = (0usize, 0usize);
        for path in &files {
            let Ok(prob) = read_nl_file(path) else {
                continue;
            };
            let bodies: Vec<_> = (0..prob.m).map(|k| prob.con_expr(k)).collect();
            let has_funcall = bodies.iter().any(|b| {
                let mut ids = std::collections::BTreeSet::new();
                crate::nl_external::collect_funcall_ids(b, &mut ids);
                !ids.is_empty()
            });
            if has_funcall {
                continue;
            }
            for dag in [false, true] {
                let mut roots = Vec::new();
                for b in &bodies {
                    split_body(b, dag, &mut roots);
                }
                check_chunkings(&roots, &format!("{} frontend_dag={dag}", path.display()));
            }
            checked += 1;
            flat_only += usize::from(!hybrid_supports(bodies.iter().map(|b| &**b)));
        }
        eprintln!("[lowered] fixtures checked={checked} flat_only={flat_only}");
        assert!(checked >= 50, "only {checked} fixtures reached the check");
        // Measured: 0. The flat-only branch is
        // `opcodes_the_hybrid_refuses_leave_flat_tapes_exact`'.
        let _ = flat_only;
    }

    /// Opcodes the hybrid tape refuses, inside shared bodies, in a chunk
    /// after one it would have accepted: the model gets flat tapes only, and
    /// they are still exact.
    #[test]
    fn opcodes_the_hybrid_refuses_leave_flat_tapes_exact() {
        use crate::nl_reader::CmpOp;
        let shared = cse(bin(BinOp::Mul, v(0), v(1)));
        let gate = cse(Expr::Cond {
            cond: Box::new(Expr::Compare(
                CmpOp::Lt,
                Box::new(shared.clone()),
                Box::new(c(1.0)),
            )),
            then_: Box::new(Expr::MinList(vec![
                shared.clone(),
                v(2),
                bin(BinOp::Pow, v(3), c(-2.0)),
            ])),
            else_: Box::new(Expr::MaxList(vec![v(4), shared.clone()])),
        });
        let logic = Expr::And(
            Box::new(Expr::Not(Box::new(gate.clone()))),
            Box::new(Expr::Or(Box::new(shared.clone()), Box::new(v(5)))),
        );
        let rows = [
            Expr::Sum(vec![
                shared.clone(),
                Expr::Unary(UnaryOp::Exp, Box::new(shared.clone())),
            ]),
            Expr::Sum(vec![
                gate.clone(),
                bin(BinOp::Mul, c(2.0), gate.clone()),
                logic,
            ]),
        ];
        for dag in [false, true] {
            let roots = split_all(&rows, dag);
            let first = split_all(&rows[..1], dag).len();
            let what = format!("refused opcodes, frontend_dag={dag}");
            let low = lower_chunks(&[&roots[..first], &roots[first..]]);
            assert!(!low.hybrid_supported());
            check(&low, &roots, &what);
            check_chunkings(&roots, &what);
        }
    }

    /// What the form holds against the flat tapes it replaces, on the
    /// gh#1261 kinetics shape: per step, five rate bodies `k·y_a·y_b`, each
    /// row `0.01·(r_a − r_b + 2·r_c)` over the step's rates.
    ///
    /// Measured: under the `.nl` split the rates stay `Cse`s, so the form
    /// holds each once and is smaller than the flat tapes. Under the
    /// frontend-DAG split, which is how `pounce-py` builds, each rate is a
    /// summand's hand-off and the split looks through it, so no summand
    /// reaches a `Cse` at all and the form *is* the flat tapes, op for op.
    /// The form is then a transient copy of every tape until `finish`.
    #[test]
    fn what_the_form_holds_on_kinetics_rows() {
        let (steps, states) = (64usize, 28usize);
        let mut rows = Vec::new();
        for k in 0..steps {
            let y = |s: usize| v(k * states + s % states);
            let rates: Vec<Expr> = (0..5)
                .map(|j| {
                    cse(bin(
                        BinOp::Mul,
                        bin(BinOp::Mul, c(0.5 + j as f64), y(j)),
                        y(j + 3),
                    ))
                })
                .collect();
            for s in 0..states {
                let (a, b, cc) = (s % 5, (s + 2) % 5, (s + 4) % 5);
                rows.push(bin(
                    BinOp::Mul,
                    c(0.01),
                    Expr::Sum(vec![
                        rates[a].clone(),
                        Expr::Unary(UnaryOp::Neg, Box::new(rates[b].clone())),
                        bin(BinOp::Mul, c(2.0), rates[cc].clone()),
                    ]),
                ));
            }
        }
        let m = rows.len() as f64;
        let mut held = [0usize; 2];
        for (i, dag) in [false, true].into_iter().enumerate() {
            let roots = split_all(&rows, dag);
            let low = lower_chunks(&roots.chunks(states * 3).collect::<Vec<_>>());
            check(&low, &roots, &format!("kinetics, frontend_dag={dag}"));
            let (held_s, held_b) = low.held_ops();
            let flat = low.op_counts(&low.promoted()).flat;
            eprintln!(
                "[lowered] kinetics frontend_dag={dag} m={}: flat {:.0} B/row, \
                 form {:.0} B/row (summands {:.0}, bodies {:.0})",
                rows.len(),
                16.0 * flat as f64 / m,
                16.0 * (held_s + held_b) as f64 / m,
                16.0 * held_s as f64 / m,
                16.0 * held_b as f64 / m,
            );
            assert!(held_s + held_b <= flat);
            held[i] = (held_s + held_b) * 1000 / flat;
        }
        assert!(held[0] < 1000, "the .nl split must share the rates");
        assert_eq!(held[1], 1000, "the frontend split reaches no Cse here");
    }

    pub(crate) struct Lcg(pub(crate) u64);
    impl Lcg {
        pub(crate) fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        pub(crate) fn below(&mut self, n: u64) -> usize {
            (self.next() % n) as usize
        }
    }

    const POWS: [f64; 12] = [
        0.0, 1.0, 0.5, 2.0, 3.0, 5.0, 8.0, -1.0, -2.0, -7.0, 2.5, 9.0,
    ];

    fn leaf(r: &mut Lcg, pool: &[Expr]) -> Expr {
        match r.below(4) {
            0 => c(r.below(7) as f64 - 3.0),
            1 | 2 if !pool.is_empty() => pool[r.below(pool.len() as u64)].clone(),
            _ => v(r.below(12)),
        }
    }

    pub(crate) fn random_expr(r: &mut Lcg, pool: &[Expr], depth: u32) -> Expr {
        if depth == 0 {
            return leaf(r, pool);
        }
        let a = random_expr(r, pool, depth - 1);
        let b = random_expr(r, pool, depth - 1);
        match r.below(9) {
            0 => bin(BinOp::Add, a, b),
            1 => bin(BinOp::Sub, a, b),
            2 => bin(BinOp::Mul, a, b),
            3 => bin(BinOp::Div, a, b),
            4 => {
                // The exponent is a literal, a fresh `Cse` around one, or a
                // pool body (which may be a constant body, read through by
                // `peek_const` and so only touched).
                let e = match r.below(4) {
                    0 => cse(c(POWS[r.below(POWS.len() as u64)])),
                    1 if !pool.is_empty() => pool[r.below(pool.len() as u64)].clone(),
                    _ => c(POWS[r.below(POWS.len() as u64)]),
                };
                bin(BinOp::Pow, a, e)
            }
            5 => Expr::Unary(UnaryOp::Exp, Box::new(a)),
            6 => Expr::Unary(UnaryOp::Neg, Box::new(a)),
            7 => Expr::Sum(vec![a, b, leaf(r, pool)]),
            _ => leaf(r, pool),
        }
    }

    /// Rows over a pool of shared bodies, some nested in others, some bare
    /// constants used as exponents.
    pub(crate) fn random_rows(seed: u64) -> Vec<Expr> {
        let mut r = Lcg(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
        let mut pool: Vec<Expr> = Vec::new();
        for _ in 0..(1 + r.below(8)) {
            let e = if r.below(4) == 0 {
                c(POWS[r.below(POWS.len() as u64)])
            } else {
                let d = 1 + r.below(3) as u32;
                random_expr(&mut r, &pool, d)
            };
            pool.push(cse(e));
        }
        (0..(1 + r.below(10)))
            .map(|_| {
                let terms: Vec<Expr> = (0..(1 + r.below(4)))
                    .map(|_| {
                        let d = 1 + r.below(3) as u32;
                        let t = random_expr(&mut r, &pool, d);
                        match r.below(4) {
                            0 => bin(BinOp::Mul, c(r.below(5) as f64 - 2.5), t),
                            1 => Expr::Unary(UnaryOp::Neg, Box::new(t)),
                            _ => t,
                        }
                    })
                    .collect();
                if r.below(3) == 0 {
                    bin(BinOp::Mul, c(0.25), Expr::Sum(terms))
                } else {
                    Expr::Sum(terms)
                }
            })
            .collect()
    }

    #[test]
    fn replays_both_builders_on_random_shared_dags() {
        let mut promoting = 0usize;
        for seed in 0..300u64 {
            let rows = random_rows(seed);
            for dag in [false, true] {
                let roots = split_all(&rows, dag);
                let p = check_chunkings(&roots, &format!("seed {seed}, frontend_dag={dag}"));
                promoting += usize::from(p > 0);
            }
        }
        assert!(
            promoting >= 300,
            "only {promoting} of 600 cases promote a body"
        );
    }

    /// A copy of `e` with its sharing, `Cse` for `Cse`: an original body
    /// reached again maps to the same copy while that copy is alive.
    pub(crate) fn copy_dag(e: &Expr, copies: &mut HashMap<usize, Weak<Expr>>) -> Expr {
        let mut rec = |x: &Expr| Box::new(copy_dag(x, copies));
        match e {
            Expr::Const(_) | Expr::Var(_) => e.clone(),
            Expr::Binary(op, a, b) => Expr::Binary(*op, rec(a), rec(b)),
            Expr::Unary(op, a) => Expr::Unary(*op, rec(a)),
            Expr::Sum(args) => Expr::Sum(args.iter().map(|a| copy_dag(a, copies)).collect()),
            Expr::Cse(body) => {
                let key = Arc::as_ptr(body) as usize;
                if let Some(done) = copies.get(&key).and_then(Weak::upgrade) {
                    return Expr::Cse(done);
                }
                let done = Arc::new(copy_dag(body, copies));
                copies.insert(key, Arc::downgrade(&done));
                Expr::Cse(done)
            }
            Expr::Funcall { .. } => unreachable!("lowering refuses external functions"),
            Expr::Compare(op, a, b) => Expr::Compare(*op, rec(a), rec(b)),
            Expr::And(a, b) => Expr::And(rec(a), rec(b)),
            Expr::Or(a, b) => Expr::Or(rec(a), rec(b)),
            Expr::Not(a) => Expr::Not(rec(a)),
            Expr::Cond { cond, then_, else_ } => Expr::Cond {
                cond: rec(cond),
                then_: rec(then_),
                else_: rec(else_),
            },
            Expr::MinList(args) => {
                Expr::MinList(args.iter().map(|a| copy_dag(a, copies)).collect())
            }
            Expr::MaxList(args) => {
                Expr::MaxList(args.iter().map(|a| copy_dag(a, copies)).collect())
            }
        }
    }

    pub(crate) fn cse_keys(e: &Expr, out: &mut HashSet<usize>) {
        match e {
            Expr::Const(_) | Expr::Var(_) => {}
            Expr::Binary(_, a, b) => {
                cse_keys(a, out);
                cse_keys(b, out);
            }
            Expr::Unary(_, a) => cse_keys(a, out),
            Expr::Sum(args) => args.iter().for_each(|a| cse_keys(a, out)),
            Expr::Cse(body) => {
                if out.insert(Arc::as_ptr(body) as usize) {
                    cse_keys(body, out);
                }
            }
            _ => unreachable!(),
        }
    }

    /// The streaming case itself: each chunk's trees are built only when it
    /// is added and dropped straight after, so freed addresses come back,
    /// and only a body a later chunk reaches is kept alive (as the
    /// `pounce-py` `Materializer` keeps one). The result must still be what
    /// the builders make of the whole model.
    #[test]
    fn freeing_each_chunk_as_it_is_added_changes_nothing() {
        let mut bodies = 0usize;
        for seed in 0..120u64 {
            let rows = random_rows(seed);
            let reference = split_all(&rows, false);
            // Chunks of rows, at random cuts.
            let mut r = Lcg(seed ^ 0xA5A5);
            let mut cuts = vec![0];
            while *cuts.last().unwrap() < rows.len() {
                let next = (cuts.last().unwrap() + 1 + r.below(3)).min(rows.len());
                cuts.push(next);
            }
            let chunks: Vec<&[Expr]> = cuts.windows(2).map(|w| &rows[w[0]..w[1]]).collect();
            // The last chunk that reaches each original body.
            let mut last: HashMap<usize, usize> = HashMap::new();
            for (k, ch) in chunks.iter().enumerate() {
                let mut keys = HashSet::new();
                ch.iter().for_each(|row| cse_keys(row, &mut keys));
                for key in keys {
                    last.insert(key, k);
                }
            }
            let mut copies: HashMap<usize, Weak<Expr>> = HashMap::new();
            let mut keep: Vec<(usize, Arc<Expr>)> = Vec::new();
            let mut low = LoweredSummands::default();
            for (k, ch) in chunks.iter().enumerate() {
                let copied: Vec<Expr> = ch.iter().map(|row| copy_dag(row, &mut copies)).collect();
                // Keep alive exactly the copies a later chunk reaches.
                let mut keys = HashSet::new();
                ch.iter().for_each(|row| cse_keys(row, &mut keys));
                for key in keys {
                    if last[&key] > k {
                        if let Some(a) = copies.get(&key).and_then(Weak::upgrade) {
                            keep.push((last[&key], a));
                        }
                    }
                }
                low.add_chunk(&split_all(&copied, false));
                drop(copied);
                keep.retain(|(l, _)| *l > k);
            }
            check(&low, &reference, &format!("seed {seed}, freed chunks"));
            bodies += low.n_bodies();
            check_tapes(low, &reference, &format!("seed {seed}, freed chunks"));
        }
        // These maps stay below the pruning threshold; pruning itself is
        // `prune_forgets_dead_keys_and_keeps_live_ones`'.
        assert!(bodies > 120, "the cases must make bodies");
    }

    /// Pruning forgets keys whose tree is gone, keeps the bodies, and keeps
    /// a live key.
    #[test]
    fn prune_forgets_dead_keys_and_keeps_live_ones() {
        let mut low = LoweredSummands::default();
        let live = cse(bin(BinOp::Mul, v(0), v(1)));
        for i in 0..200 {
            let dead = cse(Expr::Unary(UnaryOp::Exp, Box::new(v(i % 7))));
            let row = Expr::Sum(vec![dead.clone(), dead, live.clone()]);
            low.add_chunk(&split_all(std::slice::from_ref(&row), false));
        }
        assert_eq!(low.n_bodies(), 201);
        assert!(low.keys.len() < 100, "{} keys kept", low.keys.len());
        let Expr::Cse(arc) = &live else {
            unreachable!()
        };
        assert!(low.keys.contains_key(&(Arc::as_ptr(arc) as usize)));
    }

    /// gh#1356: the form store grows by `FORM_GROWTH`, not by doubling, on
    /// every growth, and `release_forms_from` gives back a tail only once it
    /// is `FORM_RELEASE_BYTES`, and everything at offset 0.
    #[test]
    fn the_form_store_grows_by_its_factor_and_releases_its_dead_tail() {
        let mut low = LoweredSummands::default();
        let mut caps = vec![0usize];
        // Capacities 2, 8, 32, ...: 2 * 4^9 ops end exactly full.
        for i in 0..4usize.pow(9) {
            let mut ops = vec![SummandOp::Shared(i), SummandOp::Shared(i + 1)];
            low.push_form(&mut ops);
            assert!(ops.is_empty());
            if low.sum_ops.capacity() != *caps.last().unwrap() {
                caps.push(low.sum_ops.capacity());
            }
        }
        assert!(caps.len() > 5, "{caps:?}");
        for w in caps.windows(2).skip(1) {
            assert!(
                w[1] >= FORM_GROWTH * w[0],
                "grew {} -> {}: {caps:?}",
                w[0],
                w[1]
            );
        }
        let step = FORM_RELEASE_BYTES / std::mem::size_of::<SummandOp>();
        // Less than a step dead, counting the unwritten capacity: kept.
        let (len, cap) = (low.sum_ops.len(), low.sum_ops.capacity());
        assert!(
            cap - len < step,
            "the test needs a store under a step from full"
        );
        low.release_forms_from(len - (step - 1 - (cap - len)));
        assert_eq!((low.sum_ops.len(), low.sum_ops.capacity()), (len, cap));
        // A step dead: the tail goes, and what is left is intact.
        let keep = len - step;
        low.release_forms_from(keep);
        assert_eq!((low.sum_ops.len(), low.sum_ops.capacity()), (keep, keep));
        assert_eq!(dbg(&low.sum_ops[1]), dbg(&SummandOp::Shared(1)));
        low.release_forms_from(0);
        assert_eq!(low.sum_ops.capacity(), 0);
    }

    /// A form store of several MiB, grown and then released a step at a time
    /// by `into_flat_tapes`' backwards walk, replays to `NlTnlp::build`'s
    /// tapes under every chunking. The other tests' stores stay under one
    /// release step, so they reach only the final release at offset 0.
    #[test]
    fn replays_a_form_store_released_as_it_is_laid_out() {
        let mut rows = Vec::new();
        for k in 0..10_000 {
            let y = |s: usize| v(k % 37 + s);
            let r = cse(bin(
                BinOp::Mul,
                Expr::Unary(UnaryOp::Exp, Box::new(y(0))),
                y(1),
            ));
            for s in 0..6 {
                // One summand reaching the body: held as a form.
                rows.push(bin(BinOp::Mul, bin(BinOp::Sub, r.clone(), y(s)), y(s + 2)));
            }
        }
        let roots = split_all(&rows, true);
        let low = lower_chunks(&[&roots]);
        assert!(
            low.direct.is_empty(),
            "every summand must be held as a form"
        );
        let bytes = low.sum_ops.len() * std::mem::size_of::<SummandOp>();
        assert!(bytes > 3 * FORM_RELEASE_BYTES, "{bytes} B of forms");
        check_chunkings(&roots, "a released form store");
    }
}
