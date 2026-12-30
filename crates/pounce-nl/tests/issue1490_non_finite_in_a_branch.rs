//! A non-finite literal inside an `o35` branch is part of the model, not a
//! corrupt number (gh #1490).
//!
//! Pyomo writes `Expr_if(d > 0, n/d, float("nan"))` as an `o35` whose else
//! branch is `nnan`. gh #847's screen refused the whole file for it. The value
//! counts only at a point that takes the branch, so three things are pinned:
//! where the reader accepts it, that the branch *not* taken leaves no trace in
//! the value or in any derivative, and that the branch taken is a failed
//! evaluation. `pounce-cli`'s test of the same name has the solver verdicts.

use pounce_nl::nl_reader::{NlTnlp, parse_nl_text, parse_nl_text_with_quadratic};
use pounce_nlp::tnlp::{SparsityRequest, TNLP};

/// Two free variables, one objective, one row, and a defined variable `v2`
/// that both read:
///
/// ```text
/// v2 = <v2 body>
/// min  v2 * sin(x1)    s.t.  v2 + x0*x1 <= 5
/// ```
fn model(v2: &str) -> String {
    format!(
        "g3 1 1 0\n 2 1 1 0 0\n 1 1\n 0 0\n 2 2 2\n 0 0 0 1\n 0 0 0 0 0\n 2 2\n 0 0\n 1 0 0 0 0\n\
         V2 0 0\n{v2}\n\
         C0\no0\nv2\no2\nv0\nv1\n\
         O0 0\no2\nv2\no41\nv1\n\
         x2\n0 1.0\n1 1.0\n\
         r\n1 5\n\
         b\n3\n3\n\
         k1\n1\n\
         J0 2\n0 0\n1 0\n\
         G0 2\n0 0\n1 0\n"
    )
}

/// `x1^2 / x0` where `x0 > 0`, and `dead` elsewhere. With `flipped` the test is
/// `x0 <= 0` and `dead` is the *then* branch.
fn guarded(dead: &str, flipped: bool) -> String {
    let live = "o3\no5\nv1\nn2\nv0";
    model(&if flipped {
        format!("o35\no23\nv0\nn0\n{dead}\n{live}")
    } else {
        format!("o35\no29\nv0\nn0\n{live}\n{dead}")
    })
}

/// Branch bodies holding a literal `L`: alone, and where a leaked zero adjoint
/// would become `0 * NaN`.
const DEAD: [&str; 7] = [
    "nL",
    "o2\nnL\nv1",
    "o0\no43\nv0\nnL",
    "o54\n3\nv0\nnL\nv1",
    "o2\nnL\no5\nv1\nn2",
    "o3\nv1\nnL",
    "o35\no22\nv1\nn0\nnL\no2\nnL\no2\nv0\nv1",
];
const LITERALS: [&str; 5] = ["nan", "NaN", "inf", "-inf", "1e400"];

/// Objective, gradient, row, Jacobian and Lagrangian Hessian at `x`, with the
/// two sparsity patterns ahead of the values.
fn evaluate(text: &str, x: &[f64; 2]) -> (Vec<i32>, Vec<f64>) {
    let mut t = NlTnlp::new(parse_nl_text(text).expect("model parses"));
    let info = t.get_nlp_info().expect("info");
    let (nj, nh) = (info.nnz_jac_g as usize, info.nnz_h_lag as usize);
    let mut pattern = vec![0; 2 * (nj + nh)];
    let (jac, hess) = pattern.split_at_mut(2 * nj);
    let (irow, jcol) = jac.split_at_mut(nj);
    assert!(t.eval_jac_g(None, false, SparsityRequest::Structure { irow, jcol }));
    let (irow, jcol) = hess.split_at_mut(nh);
    let structure = SparsityRequest::Structure { irow, jcol };
    assert!(t.eval_h(None, false, 1.0, None, false, structure));

    let mut out = vec![t.eval_f(x, true).unwrap_or(f64::NAN)];
    let (mut grad, mut g) = (vec![0.0; 2], vec![0.0; 1]);
    let (mut jac, mut hess) = (vec![0.0; nj], vec![0.0; nh]);
    t.eval_grad_f(x, false, &mut grad);
    t.eval_g(x, false, &mut g);
    t.eval_jac_g(Some(x), false, SparsityRequest::Values { values: &mut jac });
    t.eval_h(
        Some(x),
        false,
        1.3,
        Some(&[0.7]),
        true,
        SparsityRequest::Values { values: &mut hess },
    );
    for part in [grad, g, jac, hess] {
        out.extend(part);
    }
    (pattern, out)
}

/// The branch not taken must not reach anything the solver reads. The
/// reference is the same model with `2.5` for the literal, so the comparison
/// is exact, not to a tolerance.
#[test]
fn a_branch_not_taken_leaves_no_trace() {
    let x = [1.3, 0.7];
    for flipped in [false, true] {
        for dead in DEAD {
            let (pattern, want) = evaluate(&guarded(&dead.replace('L', "2.5"), flipped), &x);
            assert!(want.iter().all(|v| v.is_finite()), "premise: {want:?}");
            for lit in LITERALS {
                let (p, got) = evaluate(&guarded(&dead.replace('L', lit), flipped), &x);
                assert_eq!(p, pattern, "{lit} in {dead:?}: sparsity");
                let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(&got),
                    bits(&want),
                    "{lit} in {dead:?}: {got:?} {want:?}"
                );
            }
        }
    }
}

/// The other side of the same rule: where the branch *is* taken the value is
/// not finite, so the solver sees a failed evaluation.
#[test]
fn a_branch_taken_is_a_failed_evaluation() {
    for flipped in [false, true] {
        for lit in LITERALS {
            let (_, got) = evaluate(&guarded(&format!("n{lit}"), flipped), &[-1.3, 0.7]);
            // The objective, and the row after the two gradient entries.
            assert!(!got[0].is_finite() && !got[3].is_finite(), "{lit}: {got:?}");
        }
    }
}

/// Everywhere else the literal is evaluated at every point, so gh #847's
/// refusal stands: beside a conditional (before it and after it), in its
/// condition, in the condition's operands, and in the condition of a
/// conditional that is itself inside a branch.
#[test]
fn outside_a_branch_it_is_still_refused() {
    let cond = "o35\no29\nv0\nn0\nv1\nn1";
    for (body, what) in [
        ("nL".to_string(), "alone"),
        (format!("o0\nnL\n{cond}"), "before a conditional"),
        (format!("o0\n{cond}\nnL"), "after a conditional"),
        ("o35\no29\nv0\nnL\nv1\nn1".into(), "in the condition"),
        (
            "o35\no29\no2\nnL\nv0\nn0\nv1\nn1".into(),
            "in an operand of the condition",
        ),
        (
            "o35\no29\nv0\nn0\no35\no29\nv0\nnL\nv1\nn1\nn1".into(),
            "in a condition inside a then branch",
        ),
        (
            "o35\no29\nv0\nn0\nn1\no35\no29\nv0\nnL\nv1\nn1".into(),
            "in a condition inside an else branch",
        ),
    ] {
        for use_quadratic in [true, false] {
            let parse = |l: &str| {
                parse_nl_text_with_quadratic(&model(&body.replace('L', l)), use_quadratic)
            };
            parse("2.5").unwrap_or_else(|e| panic!("premise, {what}: {e}"));
            for lit in LITERALS {
                let err = parse(lit).expect_err(what);
                assert!(err.contains("invalid number"), "{lit} {what}: {err}");
            }
        }
    }
}
