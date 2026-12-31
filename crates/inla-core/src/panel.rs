//! Independent stationary AR(1) smoothers, packed by time within each tile.
use crate::{Result, Table, TableResult};

pub struct Panel {
    rows: usize,
    cols: usize,
    coupling: f64,
    diag: Vec<f64>,
    rhs: Vec<f64>,
}

impl Panel {
    /// All numeric columns other than the strictly increasing date index.
    /// A missing value skips the update and resets the next lag to zero.
    pub fn lag_weighted(table: &Table, rho: f64, tau: f64, multiplier: f64) -> TableResult<Self> {
        let dates = table.column("date")?;
        if dates.iter().any(Option::is_none)
            || dates.windows(2).any(|x| x[0] >= x[1])
            || !multiplier.is_finite()
            || multiplier <= 0.
        {
            return Err("invalid date order or multiplier".into());
        }
        let mut y = Vec::new();
        let mut w = Vec::new();
        for name in table.names.iter().filter(|s| *s != "date") {
            let mut lag = 0.;
            for x in table.column(name)? {
                let r = multiplier * x.unwrap_or(0.);
                if !(r * r).is_finite() {
                    return Err("lag overflow".into());
                }
                y.push(r);
                w.push(if x.is_some() {
                    1. / (1. + lag * lag)
                } else {
                    0.
                });
                lag = r;
            }
        }
        Ok(Self::new(table.len(), &y, &w, rho, tau)?)
    }

    pub fn size(&self) -> usize {
        self.diag.len()
    }

    /// Both arrays are series-major. Zero precision omits an observation.
    pub fn new(rows: usize, y: &[f64], weights: &[f64], rho: f64, tau: f64) -> Result<Self> {
        if rows < 2
            || y.is_empty()
            || !y.len().is_multiple_of(rows)
            || y.len() != weights.len()
            || !(rho.abs() < 1. && tau.is_finite() && tau > 0.)
        {
            return Err("invalid panel or AR1 parameters");
        }
        let cols = y.len() / rows;
        let a = tau / (1. - rho * rho);
        if !(1. / tau).is_finite()
            || !(a * a).is_finite()
            || (a * rho).powi(2) == 0. && rho != 0.
            || 1. - rho.abs() < 32. * f64::EPSILON
        {
            return Err("ill-scaled AR1 precision");
        }
        let mut diag = Vec::with_capacity(y.len());
        let mut rhs = Vec::with_capacity(y.len());
        for (first, width) in tiles(cols) {
            for t in 0..rows {
                let prior = if t == 0 || t + 1 == rows {
                    a
                } else {
                    a * (1. + rho * rho)
                };
                for c in first..first + width {
                    let i = c * rows + t;
                    let w = weights[i];
                    let b = if w == 0. { 0. } else { y[i] * w };
                    if w < 0. || !(prior + w).is_finite() || !b.is_finite() {
                        return Err("invalid panel observation");
                    }
                    diag.push(prior + w);
                    rhs.push(b);
                }
            }
        }
        Ok(Self {
            rows,
            cols,
            coupling: a * rho,
            diag,
            rhs,
        })
    }
    /// Result buffers are packed. Call unpack for series-major mean and variance.
    pub fn smooth(&self, mean: &mut [f64], var: &mut [f64]) -> Result<()> {
        if mean.len() != self.rhs.len() || var.len() != mean.len() {
            return Err("panel buffer size");
        }
        let work = |first: usize, width: usize, m: &mut [f64], v: &mut [f64]| {
            let begin = first * self.rows;
            let d = &self.diag[begin..begin + m.len()];
            let b = &self.rhs[begin..begin + m.len()];
            match width {
                12 => tile::<12>(d, b, m, v, self.coupling),
                13 => tile::<13>(d, b, m, v, self.coupling),
                _ => sweep(d, b, m, v, width, self.coupling),
            }
        };
        std::thread::scope(|scope| {
            let (mut means, mut vars) = (mean, var);
            for (first, width) in tiles(self.cols) {
                let (m, mrest) = means.split_at_mut(width * self.rows);
                let (v, vrest) = vars.split_at_mut(width * self.rows);
                (means, vars) = (mrest, vrest);
                if means.is_empty() || self.rhs.len() < 65536 {
                    work(first, width, m, v);
                } else {
                    scope.spawn(move || work(first, width, m, v));
                }
            }
        });
        Ok(())
    }
    pub fn unpack(&self, packed: &[f64]) -> Result<Vec<f64>> {
        if packed.len() != self.rhs.len() {
            return Err("panel buffer size");
        }
        let mut out = vec![0.; packed.len()];
        for (first, width) in tiles(self.cols) {
            for t in 0..self.rows {
                for c in 0..width {
                    out[(first + c) * self.rows + t] = packed[first * self.rows + t * width + c];
                }
            }
        }
        Ok(out)
    }
}

// At most four workers, one contiguous region per worker.
fn tiles(cols: usize) -> impl Iterator<Item = (usize, usize)> {
    let n = cols.min(4);
    (0..n).map(move |i| (i * cols / n, (i + 1) * cols / n - i * cols / n))
}

#[inline(always)]
fn sweep(d: &[f64], b: &[f64], m: &mut [f64], v: &mut [f64], w: usize, k: f64) {
    let n = d.len();
    assert!(w <= n && b.len() == n && m.len() == n && v.len() == n);
    for i in 0..w {
        v[i] = 1. / d[i];
        m[i] = b[i] * v[i];
    }
    let k2 = k * k;
    for i in (w..n).step_by(w) {
        let end = (i + w).min(n);
        for j in i..end {
            v[j] = 1. / (d[j] - k2 * v[j - w]);
            m[j] = (b[j] + k * m[j - w]) * v[j];
        }
    }
    for i in (0..n - w).step_by(w).rev() {
        for j in i..i + w {
            let a = k * v[j];
            m[j] += a * m[j + w];
            v[j] += a * a * v[j + w];
        }
    }
}

// Fixed-size row slices expose independent lanes to LLVM. Carry the last row
// in registers, including the zero boundary before the first observation.
fn tile<const W: usize>(d: &[f64], b: &[f64], m: &mut [f64], v: &mut [f64], k: f64) {
    let mut mean = [0.; W];
    let mut var = [0.; W];
    let k2 = k * k;
    let m = m.as_chunks_mut::<W>().0;
    let v = v.as_chunks_mut::<W>().0;
    for (((d, b), m), v) in d
        .as_chunks::<W>()
        .0
        .iter()
        .zip(b.as_chunks::<W>().0)
        .zip(m.iter_mut())
        .zip(v.iter_mut())
    {
        for j in 0..W {
            var[j] = 1. / (d[j] - k2 * var[j]);
            mean[j] = (b[j] + k * mean[j]) * var[j];
        }
        *m = mean;
        *v = var;
    }
    for (m, v) in m.iter_mut().zip(v.iter_mut()).rev().skip(1) {
        for j in 0..W {
            let a = k * v[j];
            mean[j] = m[j] + a * mean[j];
            var[j] = v[j] + a * a * var[j];
        }
        *m = mean;
        *v = var;
    }
}
