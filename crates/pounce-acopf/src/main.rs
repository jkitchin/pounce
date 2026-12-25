//! `pounce-acopf case.m`: solve a MATPOWER case.

use pounce_acopf::{Engine, Network, Options, Report, solve};
use serde_json::json;
use std::process::ExitCode;

const USAGE: &str = "\
Usage: pounce-acopf [OPTIONS] CASE.m...

Solve the AC optimal power flow of each MATPOWER case.

  --engine auto|specialized|pounce   which solver to use (default auto:
                                     specialized, then pounce if it fails)
  --json FILE                        write the solution (one case only)
  -h, --help                         show this

Exit status: 0 if every case was solved, 1 if not, 2 on bad input.";

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(message) => {
            eprintln!("pounce-acopf: {message}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<bool, String> {
    let mut options = Options::default();
    let (mut json_path, mut cases) = (None, Vec::new());
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(true);
            }
            "--engine" => {
                options.engines = match args.next().as_deref() {
                    Some("auto") => vec![Engine::Specialized, Engine::Pounce],
                    Some("specialized") => vec![Engine::Specialized],
                    Some("pounce") => vec![Engine::Pounce],
                    _ => return Err("--engine takes auto, specialized or pounce".into()),
                }
            }
            "--json" => json_path = Some(args.next().ok_or("--json takes a file name")?),
            flag if flag.starts_with('-') => return Err(format!("unknown option {flag}")),
            _ => cases.push(arg),
        }
    }
    if cases.is_empty() {
        return Err(format!("no case given\n\n{USAGE}"));
    }
    if json_path.is_some() && cases.len() > 1 {
        return Err("--json takes a single case".into());
    }
    let mut all = true;
    for path in &cases {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let name = std::path::Path::new(path)
            .file_stem()
            .map_or_else(|| path.clone(), |s| s.to_string_lossy().into_owned());
        let net = Network::from_matpower(&name, &text).map_err(|e| format!("{path}: {e}"))?;
        let report = solve(&net, &options).map_err(|e| format!("{path}: {e}"))?;
        print(&net, &report);
        all &= report.solved;
        if let Some(out) = &json_path {
            std::fs::write(out, format!("{:#}\n", to_json(&net, &report)))
                .map_err(|e| format!("{out}: {e}"))?;
        }
    }
    Ok(all)
}

fn label(engine: Engine) -> &'static str {
    match engine {
        Engine::Specialized => "specialized",
        Engine::Pounce => "pounce",
    }
}

fn print(net: &Network, report: &Report) {
    println!(
        "{}: {} buses, {} branches, {} generators",
        net.name,
        net.buses.len(),
        net.branches.len(),
        net.generators.len()
    );
    for a in &report.attempts {
        let check = a.residuals.map_or_else(String::new, |r| {
            format!(", primal {:.1e}, dual {:.1e}", r.primal, r.dual)
        });
        println!(
            "  {:<11} {} in {} iterations, {:.3} s{check}",
            label(a.engine),
            a.outcome,
            a.iterations,
            a.seconds
        );
    }
    match report.engine {
        Some(_) => println!("  cost {:.6e} in {:.3} s", report.cost, report.seconds),
        None => println!("  NOT SOLVED after {:.3} s", report.seconds),
    }
}

/// The solution in the case file's units: MW, MVAr, degrees, cost per MWh.
fn to_json(net: &Network, report: &Report) -> serde_json::Value {
    let (p, base) = (&report.point, net.base_mva);
    let bus = |i: usize| net.buses[i].id;
    let (buses, generators): (Vec<_>, Vec<_>) = if report.solved {
        (
            (0..net.buses.len())
                .map(|i| {
                    json!({
                        "bus": bus(i),
                        "vm": p.vm[i],
                        "va_deg": p.va[i].to_degrees(),
                        "price_p": p.lambda_p[i] / base,
                        "price_q": p.lambda_q[i] / base,
                    })
                })
                .collect(),
            (0..net.generators.len())
                .map(|i| {
                    json!({
                        "bus": bus(net.generators[i].bus),
                        "pg_mw": p.pg[i] * base,
                        "qg_mvar": p.qg[i] * base,
                    })
                })
                .collect(),
        )
    } else {
        (Vec::new(), Vec::new())
    };
    json!({
        "case": net.name,
        "solved": report.solved,
        "engine": report.engine.map(label),
        "cost": report.solved.then_some(report.cost),
        "seconds": report.seconds,
        "attempts": report.attempts.iter().map(|a| json!({
            "engine": label(a.engine),
            "outcome": a.outcome,
            "iterations": a.iterations,
            "seconds": a.seconds,
            "primal": a.residuals.map(|r| r.primal),
            "dual": a.residuals.map(|r| r.dual),
        })).collect::<Vec<_>>(),
        "buses": buses,
        "generators": generators,
    })
}
