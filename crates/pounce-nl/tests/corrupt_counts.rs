//! A count in a corrupt `.nl` file is an error, not an aborted process.
//!
//! The reader sized its buffers from the counts in the header and in the
//! segment headers before checking them. A flipped digit then asked for
//! gigabytes, and the allocation failure or the "capacity overflow" panic took
//! the whole process down, a Python session included.

use pounce_nl::nl_reader::parse_nl_text;

/// Two variables, one row, one objective, with every kind of counted list:
/// a sum (`o54`), a min list (`o11`), a defined variable with a linear part
/// (`V2`), `J`, `G`, `x` and `S` segments.
const MODEL: &str = "g3 1 1 0\n 2 1 1 0 0\n 1 1\n 0 0\n 2 2 2\n 0 0 0 1\n 0 0 0 0 0\n 2 2\n \
     0 0\n 0 1 0 0 0\nS0 1 tag\n0 1\nV2 1 0\n0 3\no2\nv0\nv1\nC0\no54\n3\nv0\nv1\nv2\nO0 0\n\
     o11\n2\nv0\nv1\nx2\n0 1\n1 1\nr\n1 4\nb\n0 0 5\n0 0 5\nk1\n1\nJ0 2\n0 0\n1 0\nG0 2\n0 1\n1 1\n";

#[test]
fn the_model_itself_parses() {
    let p = parse_nl_text(MODEL).expect("valid model");
    assert_eq!((p.n, p.m, p.num_obj), (2, 1, 1));
    assert_eq!(p.obj_linear, vec![(0, 1.0), (1, 1.0)]);
}

#[test]
fn an_absurd_count_is_an_error() {
    // Large enough to fail as an allocation, to overflow a byte size, and to
    // be the largest integer the field can hold.
    for big in ["99999999999", "4611686018427387904", "18446744073709551615"] {
        for (what, line, corrupt) in [
            ("variables", " 2 1 1 0 0\n", format!(" {big} 1 1 0 0\n")),
            ("constraints", " 2 1 1 0 0\n", format!(" 2 {big} 1 0 0\n")),
            ("objectives", " 2 1 1 0 0\n", format!(" 2 1 {big} 0 0\n")),
            ("sum list", "o54\n3\n", format!("o54\n{big}\n")),
            ("min list", "o11\n2\n", format!("o11\n{big}\n")),
            ("defined variable", "V2 1 0\n", format!("V2 {big} 0\n")),
            ("J", "J0 2\n", format!("J0 {big}\n")),
            ("G", "G0 2\n", format!("G0 {big}\n")),
            ("x", "x2\n", format!("x{big}\n")),
            ("suffix", "S0 1 tag\n", format!("S0 {big} tag\n")),
        ] {
            assert_eq!(MODEL.matches(line).count(), 1, "{what}");
            let text = MODEL.replace(line, &corrupt);
            assert!(parse_nl_text(&text).is_err(), "{what} = {big} was accepted");
        }
    }
}

/// An imported-function call carries its argument count in the token.
#[test]
fn an_absurd_argument_count_is_an_error() {
    for big in ["99999999999", "18446744073709551615"] {
        let text = MODEL.replace("o11\n2\n", &format!("f0 {big}\n"));
        assert!(parse_nl_text(&text).is_err(), "{big}");
    }
}

/// The header's discrete-variable census is not used to size anything, and a
/// corrupt one must not overflow when it is added up.
#[test]
fn an_absurd_discrete_census_does_not_overflow() {
    let big = "18446744073709551615";
    let census = format!(" {big} {big} {big} {big} {big}\n");
    let p = parse_nl_text(&MODEL.replacen(" 0 0 0 0 0\n", &census, 1)).expect("parses");
    let d = p.n_discrete.expect("census");
    assert_eq!(d.total(), usize::MAX);
    assert_eq!(d.integer_columns(p.n, p.nl_counts), None);
}
