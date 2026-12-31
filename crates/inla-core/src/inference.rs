use crate::{sparse::dot, Analysis, Factor, Ordering, Precision, Result};
#[derive(Clone, Copy)]
pub enum Observation {
    Missing,
    /// Zero-mean Gaussian with latent log variance x and known baseline SD.
    LogVariance {
        y: f64,
        scale: f64,
    },
    /// Constant hazard exp(x) over observed follow-up, including right censoring.
    Survival {
        time: f64,
        event: bool,
    },
    Gaussian {
        y: f64,
        precision: f64,
    },
    Poisson {
        count: u32,
        exposure: f64,
    },
    Binomial {
        successes: u32,
        trials: u32,
    },
}
impl Observation {
    // Log likelihood up to data constants, score, negative curvature, third derivative.
    fn terms(self, x: f64) -> (f64, f64, f64, f64) {
        match self {
            Self::LogVariance { y, scale } => {
                let z = if y == 0. {
                    0.
                } else {
                    (2. * (y.abs().ln() - scale.ln()) - x).exp()
                };
                (-0.5 * (x + z), (z - 1.) / 2., z / 2., z / 2.)
            }
            Self::Survival { time, event } => Self::Poisson {
                count: u32::from(event),
                exposure: time,
            }
            .terms(x),
            Self::Missing => (0., 0., 0., 0.),
            Self::Gaussian { y, precision: p } => (-0.5 * p * (y - x).powi(2), p * (y - x), p, 0.),
            Self::Poisson { count, exposure } => {
                let mu = (exposure.ln() + x).exp();
                let y = count as f64;
                (y * x - mu, y - mu, mu, -mu)
            }
            Self::Binomial { successes, trials } => {
                let y = successes as f64;
                let n = trials as f64;
                let t = (-x.abs()).exp();
                let p = if x >= 0. { 1. / (1. + t) } else { t / (1. + t) };
                let h = n * t / (1. + t).powi(2);
                (
                    if x >= 0. { (y - n) * x } else { y * x } - n * t.ln_1p(),
                    if x >= 0. {
                        (y - n) + n * t / (1. + t)
                    } else {
                        y - n * p
                    },
                    h,
                    h * (2. * p - 1.),
                )
            }
        }
    }
}
pub struct Posterior {
    pub mode: Vec<f64>,
    pub mean: Vec<f64>,
    pub variance: Vec<f64>,
    pub log_evidence: f64,
}
impl Posterior {
    fn checked(self) -> Result<Self> {
        if !self.log_evidence.is_finite()
            || self.mean.iter().chain(&self.mode).any(|x| !x.is_finite())
            || self.variance.iter().any(|x| !x.is_finite() || *x < 0.)
        {
            return Err("invalid posterior moments");
        }
        Ok(self)
    }
}
pub struct Model<'a> {
    q: &'a Precision,
    s: Analysis,
    obs: &'a [Observation],
}
impl<'a> Model<'a> {
    pub fn new(q: &'a Precision, obs: &'a [Observation], order: Ordering) -> Result<Self> {
        if obs.len() != q.dimension()
            || obs.iter().any(|o| match *o {
                Observation::LogVariance { y, scale } => {
                    !y.is_finite() || !scale.is_finite() || scale <= 0.
                }
                Observation::Survival { time, .. } => !time.is_finite() || time <= 0.,
                Observation::Gaussian { y, precision: p } => {
                    !y.is_finite() || p <= 0. || !p.is_finite()
                }
                Observation::Poisson { exposure, .. } => exposure <= 0. || !exposure.is_finite(),
                Observation::Binomial { successes, trials } => successes > trials,
                _ => false,
            })
        {
            return Err("invalid observation vector");
        }
        Ok(Self {
            q,
            s: q.analyze(order)?,
            obs,
        })
    }
    fn optimize(
        &self,
        mut x: Vec<f64>,
        fixed: Option<usize>,
    ) -> Result<(Vec<f64>, Factor<'_>, f64)> {
        let n = x.len();
        let mut grad = vec![0.; n];
        let mut h = vec![0.; n];
        let mut candidate = x.clone();
        let mut work = h.clone();
        let mut step = vec![0.; n];
        let mut scratch = vec![0.; n];
        let mut storage = Vec::new();
        let objective = |z: &[f64], buf: &mut [f64]| {
            self.q.multiply(z, buf);
            self.obs
                .iter()
                .zip(z)
                .map(|(o, &v)| o.terms(v).0)
                .sum::<f64>()
                - 0.5 * dot(z, buf)
        };
        for _ in 0..100 {
            self.q.multiply(&x, &mut grad);
            let penalty = 0.5 * dot(&x, &grad);
            let mut value = 0.;
            for i in 0..n {
                let (ell, g, c, _) = self.obs[i].terms(x[i]);
                value += ell;
                grad[i] = g - grad[i];
                h[i] = c;
            }
            value -= penalty;
            let f = self.s.factor_in(&h, storage)?;
            f.solve_into(&grad, &mut step, &mut scratch);
            if let Some(i) = fixed {
                work.fill(0.);
                work[i] = 1.;
                f.solve_into(&work, &mut candidate, &mut scratch);
                if candidate[i] <= 0. {
                    return Err("degenerate marginal");
                }
                let a = step[i] / candidate[i];
                for (d, z) in step.iter_mut().zip(&candidate) {
                    *d -= a * z;
                }
                step[i] = 0.;
            }
            let gain = dot(&step, &grad);
            if !gain.is_finite() || !value.is_finite() {
                return Err("nonfinite objective");
            }
            if step.iter().all(|v| v.abs() < 1e-10) {
                return Ok((x, f, value));
            }
            storage = f.l;
            let mut alpha = 1.;
            loop {
                for i in 0..n {
                    candidate[i] = x[i] + alpha * step[i];
                }
                let proposed = objective(&candidate, &mut work);
                if proposed.is_finite()
                    && proposed
                        >= value + 1e-4 * alpha * gain - 16. * f64::EPSILON * (1. + value.abs())
                {
                    break;
                }
                alpha *= 0.5;
                if alpha < 1e-14 {
                    return Err("line search failed");
                }
            }
            std::mem::swap(&mut candidate, &mut x);
        }
        Err("mode failed to converge")
    }
    pub fn fit(&self) -> Result<Posterior> {
        let zero = vec![0.; self.obs.len()];
        let prior = self.s.factor(&zero)?.logdet();
        // A quadratic likelihood needs just one posterior factorization and solve.
        if self
            .obs
            .iter()
            .all(|o| matches!(o, Observation::Gaussian { .. } | Observation::Missing))
        {
            let mut h = zero;
            let mut rhs = vec![0.; self.obs.len()];
            for (i, o) in self.obs.iter().enumerate() {
                (_, rhs[i], h[i], _) = o.terms(0.);
            }
            let f = self.s.factor(&h)?;
            let mode = f.solve(&rhs);
            self.q.multiply(&mode, &mut rhs);
            let value = self
                .obs
                .iter()
                .zip(&mode)
                .map(|(o, &x)| o.terms(x).0)
                .sum::<f64>()
                - 0.5 * dot(&mode, &rhs);
            return Posterior {
                mean: mode.clone(),
                mode,
                variance: f.variances(),
                log_evidence: value + 0.5 * (prior - f.logdet()),
            }
            .checked();
        }
        let (mode, f, value) = self.optimize(zero, None)?;
        let variance = f.variances();
        let rhs: Vec<_> = (0..mode.len())
            .map(|i| 0.5 * self.obs[i].terms(mode[i]).3 * variance[i])
            .collect();
        let mut mean = f.solve(&rhs);
        for (m, x) in mean.iter_mut().zip(&mode) {
            *m += x;
        }
        Posterior {
            mode,
            mean,
            variance,
            log_evidence: value + 0.5 * (prior - f.logdet()),
        }
        .checked()
    }
    /// Local cubic expansion of the conditional Laplace log marginal near the mode.
    pub fn simplified_marginal(&self, index: usize, grid: &[f64]) -> Result<Vec<f64>> {
        let n = self.obs.len();
        if index >= n || grid.iter().any(|v| !v.is_finite()) {
            return Err("invalid marginal grid");
        }
        let (x, f, _) = self.optimize(vec![0.; n], None)?;
        let mut unit = vec![0.; n];
        unit[index] = 1.;
        let col = f.solve(&unit);
        let var = col[index];
        if var <= 0. {
            return Err("degenerate marginal");
        }
        let diag = f.variances();
        let (mut linear, mut cubic) = (0., 0.);
        for i in 0..n {
            let slope = col[i] / var;
            let third = self.obs[i].terms(x[i]).3;
            linear += 0.5 * third * slope * (diag[i] - slope * col[i]);
            cubic += third * slope.powi(3) / 6.;
        }
        Ok(grid
            .iter()
            .map(|v| {
                let d = v - x[index];
                d * (linear + d * (-0.5 / var + d * cubic))
            })
            .collect())
    }
    /// Full conditional Laplace marginal, log scale up to a common constant.
    pub fn marginal(&self, index: usize, grid: &[f64]) -> Result<Vec<f64>> {
        let n = self.obs.len();
        if index >= n || grid.iter().any(|v| !v.is_finite()) {
            return Err("invalid marginal grid");
        }
        let (x, f, _) = self.optimize(vec![0.; n], None)?;
        let mut unit = vec![0.; n];
        unit[index] = 1.;
        let col = f.solve(&unit);
        drop(f);
        if col[index] <= 0. {
            return Err("degenerate marginal");
        }
        grid.iter()
            .map(|&v| {
                let a = (v - x[index]) / col[index];
                let start = x.iter().zip(&col).map(|(u, z)| u + a * z).collect();
                let (_, f, value) = self.optimize(start, Some(index))?;
                Ok(value - 0.5 * (f.logdet() + f.solve(&unit)[index].ln()))
            })
            .collect()
    }
}
pub struct Mixture {
    pub weights: Vec<f64>,
    pub mean: Vec<f64>,
    pub variance: Vec<f64>,
}
/// Each input carries log prior density plus log quadrature volume.
pub fn integrate(nodes: &[(Posterior, f64)]) -> Result<Mixture> {
    let n = nodes.first().ok_or("empty quadrature")?.0.mean.len();
    let mut weights: Vec<_> = nodes.iter().map(|(fit, w)| fit.log_evidence + w).collect();
    let peak = weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for w in &mut weights {
        *w = (*w - peak).exp();
    }
    let total: f64 = weights.iter().sum();
    if !total.is_finite() {
        return Err("invalid weights");
    }
    let mut mean = vec![0.; n];
    let mut variance = mean.clone();
    for ((fit, _), w) in nodes.iter().zip(&mut weights) {
        if fit.mean.len() != n
            || fit.variance.len() != n
            || fit.mean.iter().any(|x| !x.is_finite())
            || fit.variance.iter().any(|x| !x.is_finite() || *x < 0.)
        {
            return Err("inconsistent latent dimensions");
        }
        *w /= total;
        for (m, x) in mean.iter_mut().zip(&fit.mean) {
            *m += *w * x;
        }
    }
    for ((fit, _), w) in nodes.iter().zip(&weights) {
        for i in 0..n {
            variance[i] += w * (fit.variance[i] + (fit.mean[i] - mean[i]).powi(2));
        }
    }
    if mean.iter().chain(&variance).any(|v| !v.is_finite()) {
        return Err("nonfinite mixture");
    }
    Ok(Mixture {
        weights,
        mean,
        variance,
    })
}

pub struct GridFit {
    pub theta: Vec<f64>,
    pub mixture: Mixture,
    /// Over the supplied bounds only, with the same data constants as the callback.
    pub log_mass: f64,
    /// Larger endpoint density relative to the highest sampled density.
    pub edge_ratio: f64,
}

/// Composite trapezoid with dyadic refinement. The callback returns the conditional
/// posterior and log prior in theta coordinates. Check edge_ratio for truncation.
pub fn integrate_1d(
    bounds: [f64; 2],
    tolerance: f64,
    max_intervals: usize,
    mut evaluate: impl FnMut(f64) -> Result<(Posterior, f64)>,
) -> Result<GridFit> {
    let [lo, hi] = bounds;
    if !(lo < hi
        && (hi - lo).is_finite()
        && tolerance > 0.
        && tolerance < 1.
        && max_intervals >= 16)
    {
        return Err("invalid integration controls");
    }
    let mut nodes = (0..=8)
        .map(|i| evaluate(lo + (hi - lo) * (i as f64 / 8.)))
        .collect::<Result<Vec<_>>>()?;
    let mut last: Option<(f64, Mixture)> = None;
    loop {
        let n = nodes.len() - 1;
        let dx = (hi - lo) / n as f64;
        let logp = |(f, p): &(Posterior, f64)| f.log_evidence + p;
        let peak = nodes.iter().map(logp).fold(f64::NEG_INFINITY, f64::max);
        let edge_ratio = (logp(&nodes[0]).max(logp(&nodes[n])) - peak).exp();
        let ends = [nodes[0].1, nodes[n].1];
        nodes[0].1 -= std::f64::consts::LN_2;
        nodes[n].1 -= std::f64::consts::LN_2;
        let log_mass = peak
            + dx.ln()
            + nodes
                .iter()
                .map(|node| (logp(node) - peak).exp())
                .sum::<f64>()
                .ln();
        let mixture = integrate(&nodes)?;
        nodes[0].1 = ends[0];
        nodes[n].1 = ends[1];
        if let Some((old, ref prev)) = last {
            let stable = |x: &[f64], y: &[f64]| {
                x.len() == y.len()
                    && x.iter()
                        .zip(y)
                        .all(|(a, b)| (a - b).abs() <= tolerance * (1. + a.abs()))
            };
            if (old - log_mass).abs() <= tolerance
                && stable(&mixture.mean, &prev.mean)
                && stable(&mixture.variance, &prev.variance)
            {
                return Ok(GridFit {
                    theta: (0..=n).map(|i| lo + i as f64 * dx).collect(),
                    mixture,
                    log_mass,
                    edge_ratio,
                });
            }
        }
        if n > max_intervals / 2 {
            return Err("quadrature failed to converge");
        }
        last = Some((log_mass, mixture));
        let mut refined = Vec::with_capacity(2 * n + 1);
        for (i, node) in nodes.into_iter().enumerate() {
            refined.push(node);
            if i < n {
                refined.push(evaluate(lo + (i as f64 + 0.5) * dx)?);
            }
        }
        nodes = refined;
    }
}
