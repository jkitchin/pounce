//! Python option values, set as the type each option is registered with.
//!
//! `add_option` and the batch options dict sort a value by its Python
//! type, and each `OptionsList` setter rejects an option registered as
//! another type. The `pounce` executable and the ASL route pass every
//! option as text, which the options file parser reads as the
//! registered type, so `tol=1` works there. These functions give the
//! Python surfaces the same reading.

use pounce_common::exception::{ExceptionKind, SolverException};
use pounce_common::options_list::OptionsList;
use pounce_common::reg_options::OptionType;
use pounce_common::throw;
use pounce_common::types::{Index, Number};

/// The type `tag` is registered with, or `None` when the list has no
/// registry or the option is unknown. An unknown option then reaches
/// the setter, which reports it.
fn registered_type(options: &OptionsList, tag: &str) -> Option<OptionType> {
    options
        .registered_options()
        .and_then(|reg| reg.get_option(tag))
        .map(|opt| opt.option_type)
}

/// Set `tag` from a Python `str`: parsed as the registered type, so
/// `tol="1e-8"` sets a number and `max_iter="500"` an integer.
pub(crate) fn set_text(
    options: &mut OptionsList,
    tag: &str,
    value: &str,
) -> Result<(), SolverException> {
    options.set_from_text(tag, value, true)
}

/// Set `tag` from a Python `float`. An integer option takes a float
/// with no fractional part, so `max_iter=1e4` sets 10000.
pub(crate) fn set_number(
    options: &mut OptionsList,
    tag: &str,
    value: Number,
) -> Result<(), SolverException> {
    if registered_type(options, tag) == Some(OptionType::OT_Integer) {
        let whole = value.fract() == 0.0
            && value >= Number::from(Index::MIN)
            && value <= Number::from(Index::MAX);
        if !whole {
            throw!(
                ExceptionKind::OPTION_INVALID,
                format!("Option \"{tag}\" takes an integer, and {value} is not one.")
            );
        }
        options.set_integer_value(tag, value as Index, true, false)?;
        return Ok(());
    }
    options.set_numeric_value(tag, value, true, false)?;
    Ok(())
}

/// Set `tag` from a Python `int`. A number option takes it as a float,
/// so `nlp_scaling_max_gradient=100` sets 100.0.
pub(crate) fn set_integer(
    options: &mut OptionsList,
    tag: &str,
    value: Index,
) -> Result<(), SolverException> {
    if registered_type(options, tag) == Some(OptionType::OT_Number) {
        options.set_numeric_value(tag, Number::from(value), true, false)?;
        return Ok(());
    }
    options.set_integer_value(tag, value, true, false)?;
    Ok(())
}
