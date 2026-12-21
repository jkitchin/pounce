//! gh#1405 — which `.nl` models may have their Hessian read by a
//! limited-memory solve.

use pounce_nl::nl_reader::{ImportedFunc, NlTnlp, parse_nl_text};
use pounce_nlp::tnlp::TNLP;

const MODEL: &str = include_str!("../../pounce-cli/tests/fixtures/mixed_scale_saddle.nl");

#[test]
fn an_nl_model_answers_from_its_algebra_unless_it_imports_a_function() {
    let plain = parse_nl_text(MODEL).unwrap();
    assert!(NlTnlp::new(plain).hessian_from_algebra());

    // The derivatives of an imported function are its library's own code.
    let mut imports = parse_nl_text(MODEL).unwrap();
    imports.imported_funcs.push(ImportedFunc {
        id: 0,
        kind: 0,
        nargs: 1,
        name: "user_fn".into(),
    });
    match NlTnlp::try_new(imports) {
        Ok(t) => assert!(!t.hessian_from_algebra()),
        Err(e) => panic!("an unused declaration should load: {e}"),
    }
}
