use crate::sparse::Constraint;
use crate::{Ordering, Precision, Result};
fn positive(x: f64) -> bool {
    x > 0. && x.is_finite()
}
pub fn ar1(n: usize, rho: f64, precision: f64) -> Result<Precision> {
    if n < 2 || !(rho.abs() < 1. && positive(precision)) {
        return Err("invalid stationary AR1");
    }
    let a = precision / (1. - rho * rho);
    Precision::new(
        n,
        (0..n)
            .map(|i| {
                (
                    i,
                    i,
                    if i == 0 || i == n - 1 {
                        a
                    } else {
                        a * (1. + rho * rho)
                    },
                )
            })
            .chain((1..n).map(|i| (i, i - 1, -a * rho))),
    )
}
/// Zero initial precisions give the intrinsic second difference penalty.
pub fn rw2(n: usize, precision: f64, level: f64, slope: f64) -> Result<Precision> {
    if n < 3
        || !positive(precision)
        || !((level == 0. && slope == 0.) || (positive(level) && positive(slope)))
    {
        return Err("invalid RW2");
    }
    let mut entries = vec![(0, 0, level + slope), (1, 1, slope), (1, 0, -slope)];
    for i in 2..n {
        for (j, x) in [1., -2., 1.].into_iter().enumerate() {
            for (k, y) in [1., -2., 1.].into_iter().enumerate().take(j + 1) {
                entries.push((i - j, i - k, precision * x * y));
            }
        }
    }
    let mut q = Precision::new(n, entries)?;
    if level == 0. {
        q.constraints.push(Constraint::sum(0..n));
        let k = n as f64;
        let norm = (k * (k * k - 1.) / 12.).sqrt();
        q.constraints.push(Constraint {
            pin: n - 1,
            terms: (0..n)
                .map(|i| (i, (i as f64 - (k - 1.) / 2.) / norm))
                .collect(),
        });
    }
    Ok(q)
}
pub fn kronecker(time: &Precision, space: &Precision) -> Result<Precision> {
    if !space.constraints.is_empty() && !time.constraints.is_empty() {
        return Err("at most one Kronecker factor may be constrained");
    }
    let n = space.dimension();
    let size = n
        .checked_mul(time.dimension())
        .ok_or("dimension overflow")?;
    let mut entries = vec![];
    for (t, col) in time.cols.iter().enumerate() {
        for &(s, a) in col {
            for (j, c) in space.cols.iter().enumerate() {
                for &(i, b) in c {
                    entries.push((s * n + i, t * n + j, a * b));
                    if s != t && i != j {
                        entries.push((s * n + j, t * n + i, a * b));
                    }
                }
            }
        }
    }
    let mut q = Precision::new(size, entries)?;
    for c in &space.constraints {
        for t in 0..time.dimension() {
            q.constraints.push(Constraint {
                pin: t * n + c.pin,
                terms: c.terms.iter().map(|&(i, a)| (t * n + i, a)).collect(),
            });
        }
    }
    for c in &time.constraints {
        for j in 0..n {
            q.constraints.push(Constraint {
                pin: c.pin * n + j,
                terms: c.terms.iter().map(|&(i, a)| (i * n + j, a)).collect(),
            });
        }
    }
    Ok(q)
}
pub fn matern(
    points: &[[f64; 2]],
    faces: &[[usize; 3]],
    range: f64,
    sigma: f64,
) -> Result<Precision> {
    if !positive(range) || !positive(sigma) {
        return Err("invalid Matérn parameters");
    }
    let n = points.len();
    let mut mass = vec![0.; n];
    let mut g = vec![std::collections::BTreeMap::new(); n];
    let mut seen = std::collections::HashSet::new();
    for &f in faces {
        let mut key = f;
        key.sort_unstable();
        if key[2] >= n || !seen.insert(key) {
            return Err("invalid mesh face");
        }
        let [a, b, c] = f.map(|i| points[i]);
        let twice = ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs();
        if !positive(twice) {
            return Err("degenerate triangle");
        }
        let edge = |j: usize| {
            let u = points[f[(j + 1) % 3]];
            let v = points[f[(j + 2) % 3]];
            [u[0] - v[0], u[1] - v[1]]
        };
        for (j, &i) in f.iter().enumerate() {
            mass[i] += twice / 6.;
            let x = edge(j);
            for (k, &h) in f.iter().enumerate() {
                let y = edge(k);
                *g[i].entry(h).or_insert(0.) += (x[0] * y[0] + x[1] * y[1]) / (2. * twice);
            }
        }
    }
    let k2 = 8. / range.powi(2);
    let tau2 = 1. / (4. * std::f64::consts::PI * k2 * sigma * sigma);
    let mut entries = vec![];
    for (i, row) in g.iter_mut().enumerate() {
        if !positive(mass[i]) {
            return Err("unused vertex");
        }
        *row.entry(i).or_default() += mass[i] * k2;
        for (&j, &x) in row.iter() {
            for (&k, &y) in row.range(..=j) {
                entries.push((j, k, tau2 * x * y / mass[i]));
            }
        }
    }
    Precision::new(n, entries)
}

/// Joint precision for total effects followed by scaled ICAR effects.
/// Islands have only the independent total effect.
pub fn bym2(n: usize, edges: &[(usize, usize)], precision: f64, phi: f64) -> Result<Precision> {
    if !positive(precision) || !(0. ..1.).contains(&phi) {
        return Err("invalid BYM2 parameters");
    }
    let mut adj = vec![vec![]; n];
    let mut seen = std::collections::HashSet::new();
    for &(i, j) in edges {
        if i >= n || j >= n || i == j || !seen.insert((i.min(j), i.max(j))) {
            return Err("invalid areal edge");
        }
        adj[i].push(j);
        adj[j].push(i);
    }
    let mut visited = vec![false; n];
    let mut loc = vec![0; n];
    let mut size = n;
    let mut entries = vec![];
    let mut groups = vec![];
    for root in 0..n {
        if visited[root] {
            continue;
        }
        if adj[root].is_empty() || phi == 0. {
            entries.push((root, root, precision));
            continue;
        }
        let mut c = vec![root];
        visited[root] = true;
        let mut k = 0;
        while k < c.len() {
            let i = c[k];
            loc[i] = k;
            for &j in &adj[i] {
                if !visited[j] {
                    visited[j] = true;
                    c.push(j);
                }
            }
            k += 1;
        }
        let m = c.len();
        let mut lap = vec![];
        for &i in &c {
            lap.push((loc[i], loc[i], adj[i].len() as f64));
            for &j in &adj[i] {
                if i < j {
                    lap.push((loc[i], loc[j], -1.));
                }
            }
        }
        let mut q = Precision::new(m, lap.iter().copied())?;
        q.constraints.push(Constraint::sum(0..m));
        let v = q.analyze(Ordering::Amd)?.factor(&vec![0.; m])?.variances();
        let scale = (v.iter().map(|x| x.ln()).sum::<f64>() / m as f64).exp();
        let a = precision / (1. - phi);
        let b = (phi / precision).sqrt();
        for (k, &i) in c.iter().enumerate() {
            entries.extend([
                (i, i, a),
                (i, size + k, -a * b),
                (size + k, size + k, a * b * b),
            ]);
        }
        for (i, j, x) in lap {
            entries.push((size + i, size + j, x * scale));
        }
        groups.push(Constraint::sum(size..size + m));
        size += m;
    }
    let mut q = Precision::new(size, entries)?;
    q.constraints = groups;
    Ok(q)
}
fn rate(u: f64, alpha: f64) -> Result<f64> {
    if !positive(u) || !(alpha > 0. && alpha < 1.) {
        return Err("invalid PC calibration");
    }
    let lambda = -alpha.ln() / u;
    if !positive(lambda) {
        return Err("PC rate out of range");
    }
    Ok(lambda)
}
/// Log density with respect to log precision, P(sd > u) = alpha.
pub fn pc_precision(log_tau: f64, u: f64, alpha: f64) -> Result<f64> {
    if !log_tau.is_finite() {
        return Err("invalid log precision");
    }
    let l = rate(u, alpha)?;
    Ok(l.ln() - std::f64::consts::LN_2 - log_tau / 2. - l * (-log_tau / 2.).exp())
}
/// Joint log density in log range and log standard deviation, dimension two.
pub fn pc_matern(
    log_range: f64,
    log_sd: f64,
    range_tail: (f64, f64),
    sd_tail: (f64, f64),
) -> Result<f64> {
    if !log_range.is_finite() || !log_sd.is_finite() {
        return Err("invalid log parameter");
    }
    let a = rate(1. / range_tail.0, range_tail.1)?;
    let b = rate(sd_tail.0, sd_tail.1)?;
    Ok(a.ln() - log_range - a * (-log_range).exp() + b.ln() + log_sd - b * log_sd.exp())
}

/// Two-sided PC density on rho with base zero and P(|rho| > u)=alpha.
pub fn pc_ar1(rho: f64, u: f64, alpha: f64) -> Result<f64> {
    if !(rho.abs() < 1. && u > 0. && u < 1.) {
        return Err("invalid correlation");
    }
    let distance = |x: f64| (-(-x * x).ln_1p()).sqrt();
    let lambda = rate(distance(u), alpha)?;
    let d = distance(rho);
    let jac = if d == 0. {
        1.
    } else {
        rho.abs() / ((1. - rho * rho) * d)
    };
    Ok(lambda.ln() - std::f64::consts::LN_2 - lambda * d + jac.ln())
}
