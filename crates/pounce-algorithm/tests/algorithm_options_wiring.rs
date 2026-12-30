//! Wiring tests for algorithmic tuning constants that were registered
//! but never read (#191), so a user override was silently dropped and the
//! solver ran with the hard-coded struct default.
//!
//! Like `mu_options_wiring.rs`, these are pure wiring tests: they assert a
//! `OptionsList` set turns into the corresponding field on
//! `AlgorithmBuilder`. The numerics themselves are exercised by the
//! upstream-mirroring unit tests in `crate::ipopt_alg` /
//! `crate::ipopt_cq`.

use pounce_algorithm::alg_builder::AlgorithmBuilder;
use pounce_algorithm::application::IpoptApplication;

fn builder_from(setup: impl FnOnce(&mut IpoptApplication)) -> AlgorithmBuilder {
    let mut app = IpoptApplication::new();
    setup(&mut app);
    app.algorithm_builder_from_options()
}

#[test]
fn kappa_sigma_default_matches_registered() {
    // Untouched option ⇒ builder carries the upstream default 1e10.
    let b = builder_from(|_| {});
    assert!((b.kappa_sigma - 1e10).abs() <= 1e10 * 1e-12);
}

#[test]
fn kappa_sigma_override_flows_through() {
    let b = builder_from(|app| {
        app.options_mut()
            .set_numeric_value("kappa_sigma", 0.5, true, false)
            .unwrap();
    });
    // The documented `< 1` "disable the correction" value must survive.
    assert!((b.kappa_sigma - 0.5).abs() < 1e-12);
}

#[test]
fn kappa_d_default_matches_registered() {
    let b = builder_from(|_| {});
    assert!((b.kappa_d - 1e-5).abs() < 1e-17);
}

#[test]
fn kappa_d_override_flows_through() {
    let b = builder_from(|app| {
        app.options_mut()
            .set_numeric_value("kappa_d", 0.0, true, false)
            .unwrap();
    });
    assert_eq!(b.kappa_d, 0.0);
}

#[test]
fn tiny_step_and_divergence_defaults_match_registered() {
    let b = builder_from(|_| {});
    assert_eq!(b.tiny_step_tol, 10.0 * f64::EPSILON);
    assert_eq!(b.tiny_step_y_tol, 1e-2);
    assert_eq!(b.diverging_iterates_tol, 1e20);
}

#[test]
fn tiny_step_and_divergence_overrides_flow_through() {
    let b = builder_from(|app| {
        app.options_mut()
            .set_numeric_value("tiny_step_tol", 1e-12, true, false)
            .unwrap();
        app.options_mut()
            .set_numeric_value("tiny_step_y_tol", 1e-3, true, false)
            .unwrap();
        app.options_mut()
            .set_numeric_value("diverging_iterates_tol", 1e8, true, false)
            .unwrap();
    });
    assert_eq!(b.tiny_step_tol, 1e-12);
    assert_eq!(b.tiny_step_y_tol, 1e-3);
    assert_eq!(b.diverging_iterates_tol, 1e8);
}

/// pounce#246: the dual-divergence guard streak defaults to the registered
/// value (15, i.e. enabled) and an explicit override — including `0` to
/// disable — flows through to the builder.
#[test]
fn dual_diverging_streak_default_and_override_flow_through() {
    let b = builder_from(|_| {});
    assert_eq!(
        b.dual_diverging_streak, 0,
        "default must match registered: the guard is OFF by default (pounce#250 follow-up)"
    );

    let off = builder_from(|app| {
        app.options_mut()
            .set_integer_value("dual_diverging_streak", 0, true, false)
            .unwrap();
    });
    assert_eq!(off.dual_diverging_streak, 0, "0 disables the guard");

    let custom = builder_from(|app| {
        app.options_mut()
            .set_integer_value("dual_diverging_streak", 40, true, false)
            .unwrap();
    });
    assert_eq!(custom.dual_diverging_streak, 40);
}

#[test]
fn filter_constants_default_match_registered() {
    let b = builder_from(|_| {}).line_search;
    assert_eq!(b.eta_phi, 1e-8);
    assert_eq!(b.theta_min_fact, 1e-4);
    assert_eq!(b.theta_max_fact, 1e4);
    assert_eq!(b.gamma_phi, 1e-8);
    assert_eq!(b.gamma_theta, 1e-5);
    assert_eq!(b.s_phi, 2.3);
    assert_eq!(b.s_theta, 1.1);
    assert_eq!(b.alpha_min_frac, 0.05);
    assert_eq!(b.obj_max_inc, 5.0);
}

#[test]
fn filter_constants_override_flows_through() {
    let b = builder_from(|app| {
        let o = app.options_mut();
        for (k, v) in [
            ("eta_phi", 2e-8),
            ("theta_min_fact", 2e-4),
            ("theta_max_fact", 2e4),
            ("gamma_phi", 2e-8),
            ("gamma_theta", 2e-5),
            ("s_phi", 2.5),
            ("s_theta", 1.2),
            ("alpha_min_frac", 0.1),
            ("obj_max_inc", 6.0),
        ] {
            o.set_numeric_value(k, v, true, false).unwrap();
        }
    })
    .line_search;
    assert_eq!(b.eta_phi, 2e-8);
    assert_eq!(b.theta_min_fact, 2e-4);
    assert_eq!(b.theta_max_fact, 2e4);
    assert_eq!(b.gamma_phi, 2e-8);
    assert_eq!(b.gamma_theta, 2e-5);
    assert_eq!(b.s_phi, 2.5);
    assert_eq!(b.s_theta, 1.2);
    assert_eq!(b.alpha_min_frac, 0.1);
    assert_eq!(b.obj_max_inc, 6.0);
}

#[test]
fn soc_constants_default_match_registered() {
    let b = builder_from(|_| {}).line_search;
    assert_eq!(b.max_soc, 4);
    assert_eq!(b.kappa_soc, 0.99);
    assert_eq!(b.soc_method, 0);
}

#[test]
fn soc_constants_override_flows_through() {
    let b = builder_from(|app| {
        app.options_mut()
            .set_integer_value("max_soc", 0, true, false)
            .unwrap();
        app.options_mut()
            .set_numeric_value("kappa_soc", 0.5, true, false)
            .unwrap();
        app.options_mut()
            .set_integer_value("soc_method", 1, true, false)
            .unwrap();
    })
    .line_search;
    assert_eq!(b.max_soc, 0);
    assert_eq!(b.kappa_soc, 0.5);
    assert_eq!(b.soc_method, 1);
}

/// The SOC constants must survive `build()` onto the concrete
/// `BacktrackingLineSearch` in the assembled bundle — this covers the
/// builder → line-search assignment (`build_inner`), not just the
/// option → builder step above.
#[test]
fn soc_constants_reach_assembled_line_search() {
    let mut builder = AlgorithmBuilder::new();
    builder.line_search.max_soc = 0;
    builder.line_search.kappa_soc = 0.5;
    builder.line_search.soc_method = 1;
    let bundle = builder.build();
    assert_eq!(bundle.line_search.max_soc, 0);
    assert_eq!(bundle.line_search.kappa_soc, 0.5);
    assert_eq!(bundle.line_search.soc_method, 1);
}

/// gh#1211: `tail_soc` is off by default and the switch reaches the
/// assembled line search, not just the builder.
#[test]
fn tail_soc_flows_through_to_assembled_line_search() {
    assert!(!builder_from(|_| {}).line_search.tail_soc);
    assert!(!AlgorithmBuilder::new().build().line_search.tail_soc);
    let b = builder_from(|app| {
        app.options_mut()
            .set_string_value("tail_soc", "yes", true, false)
            .unwrap();
    });
    assert!(b.line_search.tail_soc);
    assert!(b.build().line_search.tail_soc);
}

/// gh#1324: `gondzio_mcc` is off by default, reaches the assembled search
/// direction under the default monotone strategy (the solve-level
/// half is `tests/issue_1324_gondzio_mcc.rs`), and is dropped under
/// adaptive μ.
#[test]
fn gondzio_mcc_flows_through_to_assembled_search_dir() {
    let d = builder_from(|_| {});
    assert!(!d.gondzio_mcc);
    assert_eq!(d.max_mcc, 2);
    assert!(!d.effective_gondzio_mcc());
    let b = builder_from(|app| {
        app.options_mut()
            .set_string_value("gondzio_mcc", "yes", true, false)
            .unwrap();
        app.options_mut()
            .set_integer_value("max_mcc", 3, true, false)
            .unwrap();
    });
    assert!(b.gondzio_mcc);
    assert_eq!(b.max_mcc, 3);
    assert!(b.effective_gondzio_mcc());
    let adaptive = builder_from(|app| {
        app.options_mut()
            .set_string_value("gondzio_mcc", "yes", true, false)
            .unwrap();
        app.options_mut()
            .set_string_value("mu_strategy", "adaptive", true, false)
            .unwrap();
    });
    assert!(adaptive.gondzio_mcc);
    assert!(!adaptive.effective_gondzio_mcc());
    // `max_mcc = 0` disables it too, so the flag means "will run".
    let zero = builder_from(|app| {
        app.options_mut()
            .set_string_value("gondzio_mcc", "yes", true, false)
            .unwrap();
        app.options_mut()
            .set_integer_value("max_mcc", 0, true, false)
            .unwrap();
    });
    assert!(!zero.effective_gondzio_mcc());
}

/// gh#1332: `gondzio_mcc_feasibility_gate` defaults to on and `no` reaches
/// the builder.
#[test]
fn gondzio_mcc_feasibility_gate_flows_through() {
    assert!(builder_from(|_| {}).gondzio_mcc_feasibility_gate);
    let b = builder_from(|app| {
        app.options_mut()
            .set_string_value("gondzio_mcc_feasibility_gate", "no", true, false)
            .unwrap();
    });
    assert!(!b.gondzio_mcc_feasibility_gate);
}

#[test]
fn filter_reset_constants_flow_through() {
    let d = builder_from(|_| {}).line_search;
    assert_eq!(d.max_filter_resets, 5);
    assert_eq!(d.filter_reset_trigger, 5);
    let b = builder_from(|app| {
        app.options_mut()
            .set_integer_value("max_filter_resets", 0, true, false)
            .unwrap();
        app.options_mut()
            .set_integer_value("filter_reset_trigger", 9, true, false)
            .unwrap();
    })
    .line_search;
    assert_eq!(b.max_filter_resets, 0);
    assert_eq!(b.filter_reset_trigger, 9);
}

/// gh#945's retry: registered default `yes`, and it has to reach the
/// assembled `BacktrackingLineSearch` rather than stopping at the builder —
/// the acceptor never reads it, the driver does.
#[test]
fn the_gh945_roundoff_retry_reaches_the_assembled_line_search() {
    assert!(builder_from(|_| {}).line_search.filter_theta_roundoff_retry);
    let off = builder_from(|app| {
        app.options_mut()
            .set_string_value("filter_theta_roundoff_retry", "no", true, false)
            .unwrap();
    });
    assert!(!off.line_search.filter_theta_roundoff_retry);
    assert!(!off.build().line_search.filter_theta_roundoff_retry);
    assert!(
        AlgorithmBuilder::new()
            .build()
            .line_search
            .filter_theta_roundoff_retry
    );
}

/// gh#1016's approximate-Wolfe fallback: registered default `yes`, and the
/// switch has to reach the assembled line search, which is what reads it.
#[test]
fn the_gh1016_objective_noise_wolfe_switch_reaches_the_assembled_line_search() {
    assert!(builder_from(|_| {}).line_search.objective_noise_wolfe);
    let off = builder_from(|app| {
        app.options_mut()
            .set_string_value("objective_noise_wolfe", "no", true, false)
            .unwrap();
    });
    assert!(!off.line_search.objective_noise_wolfe);
    assert!(!off.build().line_search.objective_noise_wolfe);
    assert!(
        AlgorithmBuilder::new()
            .build()
            .line_search
            .objective_noise_wolfe
    );
}

#[test]
fn refinement_constants_default_match_registered() {
    let r = builder_from(|_| {}).refinement;
    assert_eq!(r.min_refinement_steps, 1);
    assert_eq!(r.max_refinement_steps, 10);
    assert_eq!(r.residual_ratio_max, 1e-10);
    assert_eq!(r.residual_ratio_singular, 1e-5);
    assert_eq!(r.residual_improvement_factor, 0.999_999_999);
}

#[test]
fn refinement_constants_override_flows_through() {
    let r = builder_from(|app| {
        app.options_mut()
            .set_integer_value("min_refinement_steps", 2, true, false)
            .unwrap();
        app.options_mut()
            .set_integer_value("max_refinement_steps", 20, true, false)
            .unwrap();
        app.options_mut()
            .set_numeric_value("residual_ratio_max", 1e-9, true, false)
            .unwrap();
        app.options_mut()
            .set_numeric_value("residual_ratio_singular", 1e-4, true, false)
            .unwrap();
        app.options_mut()
            .set_numeric_value("residual_improvement_factor", 0.5, true, false)
            .unwrap();
    })
    .refinement;
    assert_eq!(r.min_refinement_steps, 2);
    assert_eq!(r.max_refinement_steps, 20);
    assert_eq!(r.residual_ratio_max, 1e-9);
    assert_eq!(r.residual_ratio_singular, 1e-4);
    assert_eq!(r.residual_improvement_factor, 0.5);
}

#[test]
fn perturbation_constants_default_match_registered() {
    let p = builder_from(|_| {}).perturbation;
    assert_eq!(p.max_hessian_perturbation, 1e20);
    assert_eq!(p.min_hessian_perturbation, 1e-20);
    assert_eq!(p.perturb_inc_fact_first, 100.0);
    assert_eq!(p.perturb_inc_fact, 8.0);
    assert_eq!(p.perturb_dec_fact, 1.0 / 3.0);
    assert_eq!(p.first_hessian_perturbation, 1e-4);
    assert_eq!(p.jacobian_regularization_value, 1e-8);
    assert_eq!(p.jacobian_regularization_exponent, 0.25);
    assert!(!p.perturb_always_cd);
}

#[test]
fn perturbation_constants_override_flows_through() {
    let p = builder_from(|app| {
        let o = app.options_mut();
        for (k, v) in [
            ("max_hessian_perturbation", 1e18),
            ("min_hessian_perturbation", 1e-18),
            ("perturb_inc_fact_first", 50.0),
            ("perturb_inc_fact", 4.0),
            ("perturb_dec_fact", 0.5),
            ("first_hessian_perturbation", 1e-3),
            ("jacobian_regularization_value", 1e-7),
            ("jacobian_regularization_exponent", 0.5),
        ] {
            o.set_numeric_value(k, v, true, false).unwrap();
        }
        o.set_string_value("perturb_always_cd", "yes", true, false)
            .unwrap();
    })
    .perturbation;
    assert_eq!(p.max_hessian_perturbation, 1e18);
    assert_eq!(p.min_hessian_perturbation, 1e-18);
    assert_eq!(p.perturb_inc_fact_first, 50.0);
    assert_eq!(p.perturb_inc_fact, 4.0);
    assert_eq!(p.perturb_dec_fact, 0.5);
    assert_eq!(p.first_hessian_perturbation, 1e-3);
    assert_eq!(p.jacobian_regularization_value, 1e-7);
    assert_eq!(p.jacobian_regularization_exponent, 0.5);
    assert!(p.perturb_always_cd);
}

#[test]
fn resto_constants_default_match_registered() {
    let r = builder_from(|_| {}).resto;
    assert_eq!(r.bound_mult_reset_threshold, 1e3);
    assert_eq!(r.constr_mult_reset_threshold, 0.0);
    assert_eq!(r.resto_penalty_parameter, 1e3);
    assert_eq!(r.resto_proximity_weight, 1.0);
    assert_eq!(r.required_infeasibility_reduction, 0.9);
}

/// gh#1442. `expect_infeasible_problem` has two readers, the line search and
/// the restoration phase, and the two thresholds belong to the first.
#[test]
fn expect_infeasible_problem_flows_through_to_both_readers() {
    let b = builder_from(|_| {});
    assert!(!b.line_search.expect_infeasible_problem);
    assert_eq!(b.line_search.expect_infeasible_problem_ctol, 1e-3);
    assert_eq!(b.line_search.expect_infeasible_problem_ytol, 1e8);
    assert!(!b.resto.expect_infeasible_problem);
    assert!(!b.resto.required_infeasibility_reduction_set);

    let b = builder_from(|app| {
        let o = app.options_mut();
        o.set_string_value("expect_infeasible_problem", "yes", true, false)
            .unwrap();
        for (k, v) in [
            ("expect_infeasible_problem_ctol", 1e-5),
            ("expect_infeasible_problem_ytol", 1e4),
            // The default value, but set: it must still count as the user's.
            ("required_infeasibility_reduction", 0.9),
        ] {
            o.set_numeric_value(k, v, true, false).unwrap();
        }
    });
    assert!(b.line_search.expect_infeasible_problem);
    assert_eq!(b.line_search.expect_infeasible_problem_ctol, 1e-5);
    assert_eq!(b.line_search.expect_infeasible_problem_ytol, 1e4);
    assert!(b.resto.expect_infeasible_problem);
    assert!(b.resto.required_infeasibility_reduction_set);
}

/// #551 / #677. `max_resto_iter` is the one option in this file whose
/// builder default deliberately does **not** match the registered one:
/// the registry declares upstream's `3000000`, pounce has capped
/// successive restoration iterations at `3000` since the cap landed, and
/// wiring the option must not change what an unset option does. The
/// mismatch is asserted rather than described, so adopting upstream's
/// number is a deliberate act with a failing test attached.
#[test]
fn max_resto_iter_default_is_pounces_cap_not_the_registered_one() {
    let r = builder_from(|_| {}).resto;
    assert_eq!(r.max_resto_iter, 3000);
    // Reaching this one is a failed restoration, not a limit the caller
    // asked for (gh#1492).
    assert!(!r.max_resto_iter_set);
}

#[test]
fn max_resto_iter_override_flows_through() {
    let r = builder_from(|app| {
        app.options_mut()
            .set_integer_value("max_resto_iter", 17, true, false)
            .unwrap();
    })
    .resto;
    assert_eq!(r.max_resto_iter, 17);
    assert!(r.max_resto_iter_set);
}

#[test]
fn resto_constants_override_flows_through() {
    let r = builder_from(|app| {
        let o = app.options_mut();
        for (k, v) in [
            ("bound_mult_reset_threshold", 5e2),
            ("constr_mult_reset_threshold", 3.0),
            ("resto_penalty_parameter", 2e3),
            ("resto_proximity_weight", 2.0),
            ("required_infeasibility_reduction", 0.25),
        ] {
            o.set_numeric_value(k, v, true, false).unwrap();
        }
    })
    .resto;
    assert_eq!(r.bound_mult_reset_threshold, 5e2);
    assert_eq!(r.constr_mult_reset_threshold, 3.0);
    assert_eq!(r.resto_penalty_parameter, 2e3);
    assert_eq!(r.resto_proximity_weight, 2.0);
    assert_eq!(r.required_infeasibility_reduction, 0.25);
}

/// gh #532. `dual_inf_scale_kappa` is only *read* when the user sets it
/// explicitly (`read_num` returns `None` otherwise), so the registered default
/// and the `ConvCheckOptions` default have to be the same number — a drift
/// between them would ship a value nobody chose and no test would see it.
#[test]
fn dual_inf_scale_kappa_default_matches_registered() {
    let app = IpoptApplication::new();
    let (registered, found) = app
        .options()
        .get_numeric_value("dual_inf_scale_kappa", "")
        .unwrap();
    assert!(
        !found,
        "the option must read as unset until the user sets it"
    );
    assert_eq!(registered, 1.0, "registered default");
    let b = builder_from(|_| {});
    assert_eq!(
        b.conv_check.dual_inf_scale_kappa, registered,
        "the struct default and the registered default must agree"
    );
}

#[test]
fn dual_inf_scale_kappa_override_flows_through() {
    // Including the documented `0` opt-out, which a `found`-less read would
    // silently drop back to the default — the exact #191 failure mode.
    for value in [0.0, 8.0] {
        let b = builder_from(|app| {
            app.options_mut()
                .set_numeric_value("dual_inf_scale_kappa", value, true, false)
                .unwrap();
        });
        assert_eq!(b.conv_check.dual_inf_scale_kappa, value);
    }
}

/// gh#678 — `alpha_red_factor` was registered, range-checked and
/// accepted, but never copied out of the `OptionsList`, so the line
/// search always backtracked by the hard-coded 0.5. It was the last
/// unwired field of the ten on `BacktrackingLineSearch`; the other nine
/// (including the `max_soc` block right beside it) were already
/// covered. Note that a name grep does *not* find this class of bug:
/// `alpha_red_factor` has eleven hits in `backtracking.rs` and a real
/// read site, so the option looks consumed. Only the assignment path
/// tells you, which is what these two tests walk.
#[test]
fn alpha_red_factor_default_matches_registered() {
    // Untouched option ⇒ builder carries the registered default 0.5,
    // which is also `BacktrackingLineSearch::new`'s hard-coded default.
    // That equality is the whole reason wiring this moves no default
    // trajectory, so it is asserted rather than assumed.
    let b = builder_from(|_| {}).line_search;
    assert_eq!(b.alpha_red_factor, 0.5);
}

#[test]
fn alpha_red_factor_override_flows_through() {
    let b = builder_from(|app| {
        app.options_mut()
            .set_numeric_value("alpha_red_factor", 0.2, true, false)
            .unwrap();
    })
    .line_search;
    assert_eq!(b.alpha_red_factor, 0.2);
}

/// The option must survive `build()` onto the concrete
/// `BacktrackingLineSearch` in the assembled bundle. This is the step
/// that was actually missing in gh#678 — `application.rs` had no read
/// *and* `alg_builder.rs` had no assignment, so covering only the
/// option → builder hop above would leave half the gap untested.
#[test]
fn alpha_red_factor_reaches_assembled_line_search() {
    let mut builder = AlgorithmBuilder::new();
    builder.line_search.alpha_red_factor = 0.2;
    let bundle = builder.build();
    assert_eq!(bundle.line_search.alpha_red_factor, 0.2);
}

/// gh#884's two detector thresholds. Registered *and* read: the failure
/// this file exists for is an option that is accepted and dropped, and
/// both of these have a documented off value that has to survive the trip
/// — `dual_divergence_retry_step_tol=0` is the finer of the fix's two
/// kill switches, and it is only a kill switch if it arrives.
#[test]
fn dual_divergence_retry_thresholds_default_match_registered() {
    let b = builder_from(|_| {});
    assert_eq!(b.dual_divergence_retry_step_tol, 1e-5);
    assert_eq!(b.dual_divergence_retry_du_floor, 1e2);
}

#[test]
fn dual_divergence_retry_thresholds_override_flows_through() {
    let b = builder_from(|app| {
        let o = app.options_mut();
        o.set_numeric_value("dual_divergence_retry_step_tol", 0.0, true, false)
            .unwrap();
        o.set_numeric_value("dual_divergence_retry_du_floor", 1e4, true, false)
            .unwrap();
    });
    assert_eq!(b.dual_divergence_retry_step_tol, 0.0);
    assert_eq!(b.dual_divergence_retry_du_floor, 1e4);
}

// gh#1098: both pounce extensions default to their registered values and
// accept an override. Both are opt-in; the defaults are upstream's.
#[test]
fn ftb_centrality_floor_default_and_off() {
    let b = builder_from(|_| {});
    assert_eq!(b.ftb_centrality_floor, 0.0);
    let b = builder_from(|app| {
        app.options_mut()
            .set_numeric_value("ftb_centrality_floor", 0.01, true, false)
            .unwrap();
    });
    assert!((b.ftb_centrality_floor - 0.01).abs() < 1e-15);
}

#[test]
fn perturb_slack_fact_default_and_upstream() {
    let b = builder_from(|_| {});
    assert_eq!(b.perturbation.perturb_slack_fact, 1.0);
    let b = builder_from(|app| {
        app.options_mut()
            .set_numeric_value("perturb_slack_fact", 0.03, true, false)
            .unwrap();
    });
    assert!((b.perturbation.perturb_slack_fact - 0.03).abs() < 1e-15);
}

#[test]
fn perturb_slack_max_rows_default_and_upstream() {
    let b = builder_from(|_| {});
    assert_eq!(b.perturbation.perturb_slack_max_rows, 1000);
    // `0` disables the cap; with `perturb_slack_fact=1` that is upstream.
    let b = builder_from(|app| {
        app.options_mut()
            .set_integer_value("perturb_slack_max_rows", 0, true, false)
            .unwrap();
    });
    assert_eq!(b.perturbation.perturb_slack_max_rows, 0);
}
