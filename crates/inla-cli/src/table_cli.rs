use inla_core::*;
use serde_json::json;

pub fn series(args: &[String]) -> TableResult<()> {
    let [path, name, family, rho, tau, scale] = args else {
        return Err("series FILE COLUMN gaussian|sv RHO TAU|pc SCALE".into());
    };
    let table = Table::read(path, &[name])?;
    let rho = rho.parse()?;
    let scale: f64 = scale.parse()?;
    if !(scale > 0. && scale.is_finite()) {
        return Err("invalid scale".into());
    }
    let obs = table
        .column(name)?
        .iter()
        .map(|x| match (family.as_str(), x) {
            ("gaussian" | "sv", None) => Ok(Observation::Missing),
            ("gaussian", &Some(y)) => Ok(Observation::Gaussian {
                y,
                precision: 1. / scale.powi(2),
            }),
            ("sv", &Some(y)) => Ok(Observation::LogVariance { y, scale }),
            _ => Err("expected gaussian or sv"),
        })
        .collect::<Result<Vec<_>>>()?;
    let fit = |precision| {
        let q = ar1(obs.len(), rho, precision)?;
        Model::new(&q, &obs, Ordering::Natural)?.fit()
    };
    let (mean, var) = if tau == "pc" {
        let grid = integrate_1d([-10., 18.], 1e-5, 512, |t| {
            Ok((fit(t.exp())?, pc_precision(t, 1., 0.05)?))
        })?;
        eprintln!(
            "{}",
            json!({"theta":grid.theta,"weights":grid.mixture.weights,"endpoint_ratio":grid.edge_ratio})
        );
        (grid.mixture.mean, grid.mixture.variance)
    } else {
        let post = fit(tau.parse()?)?;
        (post.mean, post.variance)
    };
    println!("row,mean,variance");
    for (i, (m, v)) in mean.iter().zip(var).enumerate() {
        println!("{},{m},{v}", i + 1)
    }
    Ok(())
}

pub fn regression(args: &[String]) -> TableResult<()> {
    let [path, outcome, features, method, options @ ..] = args else {
        return Err("regress FILE Y X1,X2 METHOD [CLUSTER|LAGS|DRAWS]".into());
    };
    let cluster = matches!(method.as_str(), "crv1" | "crv2" | "crv3");
    let needs_arg = cluster || matches!(method.as_str(), "hac" | "wild");
    if options.len() != usize::from(needs_arg) {
        return Err("wrong number of regression options".into());
    }
    let mut fields = vec![outcome.as_str()];
    fields.extend(features.split(','));
    let mut labels = fields.clone();
    labels[0] = "(Intercept)";
    if cluster {
        fields.push(&options[0]);
    }
    let mut selected = fields.clone();
    selected.sort_unstable();
    selected.dedup();
    let table = Table::read(path, &selected)?;
    let cols = fields
        .iter()
        .map(|s| table.column(s))
        .collect::<TableResult<Vec<_>>>()?;
    let (mut x, mut y, mut ids) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..table.len() {
        if cols.iter().any(|c| c[i].is_none()) {
            continue;
        }
        y.push(cols[0][i].unwrap());
        x.push(1.);
        for col in &cols[1..labels.len()] {
            x.push(col[i].unwrap());
        }
        if cluster {
            let id = cols[labels.len()][i].unwrap();
            if id.fract() != 0. || id.abs() > 9007199254740991. {
                return Err("expected integer cluster IDs".into());
            }
            ids.push(id as i64);
        }
    }
    let fit = Regression::fit(&x, &y, None)?;
    use Covariance::*;
    let kind = match method.as_str() {
        "classical" => Classical,
        "hc0" => Hc0,
        "hc1" => Hc1,
        "hc2" => Hc2,
        "hc3" => Hc3,
        "crv1" => Crv1(&ids),
        "crv2" => Crv2(&ids),
        "crv3" => Crv3(&ids),
        "hac" => Hac(options[0].parse()?),
        "wild" => Wild {
            draws: options[0].parse()?,
            seed: 42,
        },
        _ => return Err("unknown covariance".into()),
    };
    println!(
        "{}",
        json!({"n":y.len(),"dropped":table.len()-y.len(),"rank":fit.rank,"terms":labels,
        "coefficients":fit.coefficients,"covariance":method,"se":fit.standard_errors(kind)?,
        "max_leverage":fit.leverage.iter().copied().fold(0.,f64::max)})
    );
    Ok(())
}

pub fn panel(args: &[String]) -> TableResult<()> {
    let [path, rho, tau, multiplier] = args else {
        return Err("panel FILE RHO TAU MULTIPLIER".into());
    };
    let table = Table::read(path, &[])?;
    let panel = Panel::lag_weighted(&table, rho.parse()?, tau.parse()?, multiplier.parse()?)?;
    let mut mean = vec![0.; panel.size()];
    let mut var = mean.clone();
    panel.smooth(&mut mean, &mut var)?;
    let (mean, var) = (panel.unpack(&mean)?, panel.unpack(&var)?);
    let mut writer = csv::Writer::from_writer(std::io::stdout().lock());
    writer.write_record(["series", "date", "mean", "variance"])?;
    let dates = table.column("date")?;
    for (i, name) in table.names.iter().filter(|s| *s != "date").enumerate() {
        for (t, date) in dates.iter().enumerate() {
            let j = i * table.len() + t;
            writer.serialize((name, date, mean[j], var[j]))?;
        }
    }
    writer.flush()?;
    Ok(())
}
