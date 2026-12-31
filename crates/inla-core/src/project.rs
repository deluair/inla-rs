//! Gaussian observations of sparse linear combinations of latent coordinates.
use crate::{sparse::dot, Ordering, Precision, Result};

pub struct Measurement {
    pub terms: Vec<(usize, f64)>,
    pub y: f64,
    pub precision: f64,
}
pub struct GaussianFit {
    pub mean: Vec<f64>,
    pub variance: Vec<f64>,
    /// Includes all Gaussian normalizing constants.
    pub log_evidence: f64,
    pub waic: f64,
    pub effective_parameters: f64,
    /// Exact leave-one-out predictive log densities in measurement order.
    pub log_cpo: Vec<f64>,
    pub fitted: Vec<f64>,
    pub fitted_variance: Vec<f64>,
}

/// Barycentric linear FEM projector. Supply the enclosing triangle's indices.
pub fn projector(points: &[[f64; 2]], face: [usize; 3], at: [f64; 2]) -> Result<Vec<(usize, f64)>> {
    if face.iter().any(|&i| i >= points.len()) {
        return Err("invalid face");
    }
    let [a, b, c] = face.map(|i| points[i]);
    let area =
        |b: [f64; 2], c: [f64; 2]| (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    let det = area(b, c);
    let x = area(at, c) / det;
    let y = area(b, at) / det;
    let w = [1. - x - y, x, y];
    if !det.is_finite() || w.iter().any(|v| !(-1e-12..=1. + 1e-12).contains(v)) {
        return Err("outside or degenerate triangle");
    }
    Ok(face.into_iter().zip(w).collect())
}

/// Exact posterior and pointwise diagnostics. One additional solve per row for
/// a_i' H^-1 a_i. Intended for sparse projectors and moderate observation counts.
pub fn gaussian_projected(
    q: &Precision,
    obs: &[Measurement],
    order: Ordering,
) -> Result<GaussianFit> {
    let n = q.dimension();
    let mut rhs = vec![0.; n];

    let mut entries = Vec::new();
    for (j, col) in q.cols.iter().enumerate() {
        entries.extend(col.iter().map(|&(i, v)| (i, j, v)));
    }
    let mut log_norm = 0.;
    for row in obs {
        let p = row.precision;
        if row.terms.is_empty() || !row.y.is_finite() || !p.is_finite() || p <= 0. {
            return Err("invalid measurement");
        }
        log_norm += p.ln() - std::f64::consts::TAU.ln();
        for (pos, &(i, a)) in row.terms.iter().enumerate() {
            if i >= n || !a.is_finite() || row.terms[..pos].iter().any(|&(j, _)| i == j) {
                return Err("invalid or duplicate projection index");
            }
            rhs[i] += p * a * row.y;
            for &(j, b) in &row.terms[..=pos] {
                entries.push((i, j, p * a * b));
            }
        }
    }
    let mut h = Precision::new(n, entries)?;
    h.constraints.clone_from(&q.constraints);
    let mut work = vec![0.; n];
    let prior = q.analyze(order)?.factor(&work)?.logdet();
    let analysis = h.analyze(order)?;
    let factor = analysis.factor(&work)?;
    let mean = factor.solve(&rhs);
    let variance = factor.variances();
    q.multiply(&mean, &mut work);
    let mut deviance = dot(&mean, &work);
    work.fill(0.);
    let mut scratch = vec![0.; n];
    let mut col = vec![0.; n];
    let mut fit = GaussianFit {
        mean,
        variance,
        log_evidence: 0.,
        waic: 0.,
        effective_parameters: 0.,
        fitted: Vec::new(),
        fitted_variance: Vec::new(),
        log_cpo: Vec::new(),
    };
    for row in obs {
        let p = row.precision;
        let mut m = 0.;
        for &(i, a) in &row.terms {
            work[i] = a;
            m += a * fit.mean[i];
        }
        factor.solve_into(&work, &mut col, &mut scratch);
        let v = dot(&work, &col);
        for &(i, _) in &row.terms {
            work[i] = 0.;
        }
        let l = p * v;
        if !(0.0..1.).contains(&l) {
            return Err("unstable predictive leverage");
        }
        let e = p * (row.y - m).powi(2);
        deviance += e;
        let constant = p.ln() - std::f64::consts::TAU.ln();
        let penalty = e * l + 0.5 * l * l;
        fit.effective_parameters += penalty;
        fit.waic += l.ln_1p() - constant + e / (1. + l) + 2. * penalty;
        fit.log_cpo
            .push(0.5 * (constant + (-l).ln_1p() - e / (1. - l)));
        fit.fitted.push(m);
        fit.fitted_variance.push(v);
    }
    fit.log_evidence = 0.5 * (log_norm + prior - factor.logdet() - deviance);
    if !fit.log_evidence.is_finite() || !fit.waic.is_finite() {
        return Err("nonfinite Gaussian fit");
    }
    Ok(fit)
}
