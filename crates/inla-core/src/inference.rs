use crate::{sparse::dot, Analysis, Ordering, Precision, Result};
#[derive(Clone, Copy)]
pub enum Observation {
    Missing,
    Gaussian { y: f64, precision: f64 },
    Poisson { count: u32, exposure: f64 },
    Binomial { successes: u32, trials: u32 },
}
impl Observation {
    // Log likelihood up to data constants, score, negative curvature, third derivative.
    fn terms(self, x: f64) -> (f64, f64, f64, f64) {
        match self {
            Self::Missing => (0., 0., 0., 0.),
            Self::Gaussian { y, precision: p } => (-0.5 * p * (y - x).powi(2), p * (y - x), p, 0.),
            Self::Poisson { count, exposure } => {
                let mu = exposure * x.exp();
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
                    y * x - n * (x.max(0.) + t.ln_1p()),
                    y - n * p,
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
pub struct Model<'a> {
    q: &'a Precision,
    s: Analysis,
    obs: &'a [Observation],
}
impl<'a> Model<'a> {
    pub fn new(q: &'a Precision, obs: &'a [Observation], order: Ordering) -> Result<Self> {
        if obs.len() != q.dimension()
            || obs.iter().any(|o| match *o {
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
    fn optimize(&self, mut x: Vec<f64>, fixed: Option<usize>) -> Result<(Vec<f64>, Vec<f64>, f64)> {
        let n = x.len();
        let mut grad = vec![0.; n];
        let mut h = vec![0.; n];
        let mut candidate = x.clone();
        let mut work = h.clone();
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
            let value = objective(&x, &mut grad);
            for i in 0..n {
                let (_, g, c, _) = self.obs[i].terms(x[i]);
                grad[i] = g - grad[i];
                h[i] = c;
            }
            let f = self.s.factor(&h)?;
            let mut step = f.solve(&grad);
            if let Some(i) = fixed {
                work.fill(0.);
                work[i] = 1.;
                let col = f.solve(&work);
                let a = step[i] / col[i];
                for (d, z) in step.iter_mut().zip(col) {
                    *d -= a * z;
                }
                step[i] = 0.;
            }
            let gain = dot(&step, &grad);
            if !gain.is_finite() || !value.is_finite() {
                return Err("nonfinite objective");
            }
            if step.iter().all(|v| v.abs() < 1e-10) {
                return Ok((x, h, value));
            }
            let mut alpha = 1.;
            loop {
                for i in 0..n {
                    candidate[i] = x[i] + alpha * step[i];
                }
                if objective(&candidate, &mut work)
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
        let (mode, h, value) = self.optimize(zero, None)?;
        let f = self.s.factor(&h)?;
        let variance = f.variances();
        let rhs: Vec<_> = (0..mode.len())
            .map(|i| 0.5 * self.obs[i].terms(mode[i]).3 * variance[i])
            .collect();
        let mut mean = f.solve(&rhs);
        for (m, x) in mean.iter_mut().zip(&mode) {
            *m += x;
        }
        Ok(Posterior {
            mode,
            mean,
            variance,
            log_evidence: value + 0.5 * (prior - f.logdet()),
        })
    }
    /// Local cubic expansion of the conditional Laplace log marginal near the mode.
    pub fn simplified_marginal(&self, index: usize, grid: &[f64]) -> Result<Vec<f64>> {
        let n = self.obs.len();
        if index >= n || grid.iter().any(|v| !v.is_finite()) {
            return Err("invalid marginal grid");
        }
        let (x, h, _) = self.optimize(vec![0.; n], None)?;
        let f = self.s.factor(&h)?;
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
        let (x, h, _) = self.optimize(vec![0.; n], None)?;
        let mut unit = vec![0.; n];
        unit[index] = 1.;
        let col = self.s.factor(&h)?.solve(&unit);
        if col[index] <= 0. {
            return Err("degenerate marginal");
        }
        grid.iter()
            .map(|&v| {
                let a = (v - x[index]) / col[index];
                let start = x.iter().zip(&col).map(|(u, z)| u + a * z).collect();
                let (_, diag, value) = self.optimize(start, Some(index))?;
                let f = self.s.factor(&diag)?;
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
        if fit.mean.len() != n || fit.variance.len() != n {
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
    Ok(Mixture {
        weights,
        mean,
        variance,
    })
}
