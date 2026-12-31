mod table_cli;
use inla_core::*;
use std::io::{self, Read};
fn run() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let order = match args.next().as_deref() {
        Some("panel") => return table_cli::panel(&args.collect::<Vec<_>>()),
        Some("series") => return table_cli::series(&args.collect::<Vec<_>>()),
        Some("regress") => return table_cli::regression(&args.collect::<Vec<_>>()),
        Some("amd") | None => Ordering::Amd,
        Some("metis") => Ordering::Metis,
        Some("natural") => Ordering::Natural,
        _ => return Err("expected series, panel, regress or [amd|metis|natural] < model".into()),
    };
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let mut tokens = input.split_whitespace();
    let mut next = || tokens.next().ok_or("incomplete input");
    let n: usize = next()?.parse()?;
    let m: usize = next()?.parse()?;
    let mut entries = vec![];
    for _ in 0..m {
        entries.push((next()?.parse()?, next()?.parse()?, next()?.parse()?));
    }
    let q = Precision::new(n, entries)?;
    let mut obs = vec![];
    for _ in 0..n {
        obs.push(match next()? {
            "-" => Observation::Missing,
            "g" => Observation::Gaussian {
                y: next()?.parse()?,
                precision: next()?.parse()?,
            },
            "sv" => Observation::LogVariance {
                y: next()?.parse()?,
                scale: next()?.parse()?,
            },
            "s" => Observation::Survival {
                time: next()?.parse()?,
                event: match next()? {
                    "1" => true,
                    "0" => false,
                    _ => return Err("expected event 0 or 1".into()),
                },
            },
            "p" => Observation::Poisson {
                count: next()?.parse()?,
                exposure: next()?.parse()?,
            },
            "b" => Observation::Binomial {
                successes: next()?.parse()?,
                trials: next()?.parse()?,
            },
            _ => return Err("expected -, g, p, b, sv or s".into()),
        });
    }
    if tokens.next().is_some() || args.next().is_some() {
        return Err("unexpected extra input".into());
    }
    let fit = Model::new(&q, &obs, order)?.fit()?;
    println!("mode,mean,variance");
    for i in 0..n {
        println!("{},{},{}", fit.mode[i], fit.mean[i], fit.variance[i]);
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1)
    }
}
