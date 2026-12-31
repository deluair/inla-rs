//! Frequentist diagnostics for the fixed-effect design, separate from posterior SDs.
use crate::Result;
use nalgebra::{DMatrix, DVector};
use std::collections::BTreeMap;

pub struct Regression {
    pub rank: usize,
    pub coefficients: Vec<f64>,
    pub residuals: Vec<f64>,
    pub leverage: Vec<f64>,
    // Thin U and V_r S_r^-1 in the estimable subspace.
    u: DMatrix<f64>,
    map: DMatrix<f64>,
}

pub enum Covariance<'a> {
    Classical,
    Hc0,
    Hc1,
    Hc2,
    Hc3,
    /// Bartlett weights and no finite sample adjustment.
    Hac(usize),
    Crv1(&'a [i64]),
    Crv2(&'a [i64]),
    Crv3(&'a [i64]),
    /// Fixed design, unrestricted Rademacher wild bootstrap.
    Wild {
        draws: usize,
        seed: u64,
    },
}

impl Regression {
    /// Row-major, including any intercept. Relative cutoff defaults to eps * max(n,p).
    pub fn fit(x: &[f64], y: &[f64], rcond: Option<f64>) -> Result<Self> {
        let n = y.len();
        if n == 0
            || x.is_empty()
            || !x.len().is_multiple_of(n)
            || x.iter().chain(y).any(|z| !z.is_finite())
        {
            return Err("invalid regression inputs");
        }
        let p = x.len() / n;
        let cutoff = rcond.unwrap_or(f64::EPSILON * n.max(p) as f64);
        if !(0.0..1.).contains(&cutoff) {
            return Err("invalid relative cutoff");
        }
        let a = DMatrix::from_row_slice(n, p, x);
        let svd = a
            .try_svd(true, true, 5. * f64::EPSILON, 1000)
            .ok_or("SVD failed")?;
        let s = svd.singular_values;
        let rank = s.iter().take_while(|&&v| v > cutoff * s[0]).count();
        if rank == 0 || rank >= n {
            return Err("zero rank or no residual degrees of freedom");
        }
        let u = svd.u.unwrap().columns(0, rank).into_owned();
        let mut map = svd.v_t.unwrap().rows(0, rank).transpose();
        for j in 0..rank {
            map.column_mut(j).scale_mut(1. / s[j]);
        }
        let y = DVector::from_column_slice(y);
        let projected = u.tr_mul(&y);
        let coefficients = (&map * &projected).as_slice().to_vec();
        let residuals = (y - &u * projected).as_slice().to_vec();
        let leverage = u.row_iter().map(|v| v.norm_squared()).collect();
        Ok(Self {
            rank,
            coefficients,
            residuals,
            leverage,
            u,
            map,
        })
    }

    /// Covariances refer to the minimum-norm coefficients when columns alias.
    pub fn covariance(&self, kind: Covariance<'_>) -> Result<DMatrix<f64>> {
        use Covariance::*;
        let n = self.residuals.len();
        let r = self.rank;
        let df = (n - r) as f64;
        let mut meat = DMatrix::zeros(r, r);
        match kind {
            Classical => meat.fill_diagonal(self.residuals.iter().map(|e| e * e).sum::<f64>() / df),
            Hc0 | Hc1 | Hc2 | Hc3 | Hac(_) => {
                let mut scores = self.u.clone();
                for (i, mut row) in scores.row_iter_mut().enumerate() {
                    let h = 1. - self.leverage[i];
                    if matches!(kind, Hc2 | Hc3) && h <= 1e-12 {
                        return Err("unit leverage");
                    }
                    row.scale_mut(
                        self.residuals[i]
                            / match kind {
                                Hc2 => h.sqrt(),
                                Hc3 => h,
                                _ => 1.,
                            },
                    );
                }
                meat = scores.tr_mul(&scores);
                if matches!(kind, Hc1) {
                    meat *= n as f64 / df;
                }
                if let Hac(lags) = kind {
                    if lags >= n {
                        return Err("invalid bandwidth");
                    }
                    for l in 1..=lags {
                        let cross = scores.rows(l, n - l).tr_mul(&scores.rows(0, n - l));
                        meat += (&cross + cross.transpose()) * (1. - l as f64 / (lags + 1) as f64);
                    }
                }
            }
            Crv1(ids) | Crv2(ids) | Crv3(ids) => {
                if ids.len() != n {
                    return Err("cluster length");
                }
                let mut groups = BTreeMap::<i64, Vec<usize>>::new();
                for (i, &id) in ids.iter().enumerate() {
                    groups.entry(id).or_default().push(i);
                }
                let g = groups.len();
                if g < 2 {
                    return Err("need multiple clusters");
                }
                let mut mean = DVector::zeros(r);
                for (idx, rows) in groups.values().enumerate() {
                    let mut score = DVector::zeros(r);
                    let mut gram = DMatrix::identity(r, r);
                    let mut u = DVector::zeros(r);
                    for &i in rows {
                        for j in 0..r {
                            u[j] = self.u[(i, j)];
                        }
                        score.axpy(self.residuals[i], &u, 1.);
                        if !matches!(kind, Crv1(_)) {
                            gram.ger(-1., &u, &u, 1.);
                        }
                    }
                    if !matches!(kind, Crv1(_)) {
                        // U_g' f(I - U_g U_g') = f(I - U_g' U_g) U_g'.
                        let eig = gram.symmetric_eigen();
                        let mut temp = eig.eigenvectors.tr_mul(&score);
                        for (t, &v) in temp.iter_mut().zip(eig.eigenvalues.iter()) {
                            if v <= 1e-12 {
                                return Err("cluster deletion loses rank");
                            }
                            *t /= if matches!(kind, Crv2(_)) { v.sqrt() } else { v };
                        }
                        score = eig.eigenvectors * temp;
                    }
                    if matches!(kind, Crv3(_)) {
                        let delta = &score - &mean;
                        mean.axpy(1. / (idx + 1) as f64, &delta, 1.);
                        meat.ger(idx as f64 / (idx + 1) as f64, &delta, &delta, 1.);
                    } else {
                        meat.ger(1., &score, &score, 1.);
                    }
                }
                meat *= match kind {
                    Crv1(_) => g as f64 / (g - 1) as f64 * (n - 1) as f64 / df,
                    Crv3(_) => (g - 1) as f64 / g as f64,
                    _ => 1.,
                }
            }
            Wild { draws, mut seed } => {
                if draws < 2 {
                    return Err("need at least two draws");
                }
                let mut mean = DVector::zeros(r);
                let mut score = DVector::zeros(r);
                for j in 1..=draws {
                    score.fill(0.);
                    for (i, &e) in self.residuals.iter().enumerate() {
                        // SplitMix64 for reproducible independent sign draws.
                        seed = seed.wrapping_add(0x9e3779b97f4a7c15);
                        let mut z = seed;
                        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                        let sign = if z >> 63 == 0 { e } else { -e };
                        for k in 0..r {
                            score[k] += sign * self.u[(i, k)];
                        }
                    }
                    score -= &mean;
                    mean.axpy(1. / j as f64, &score, 1.);
                    meat.ger((j - 1) as f64 / j as f64, &score, &score, 1.);
                }
                meat /= (draws - 1) as f64;
            }
        }
        let result = &self.map * meat * self.map.transpose();
        if result.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite covariance");
        }
        Ok(result)
    }
    pub fn standard_errors(&self, kind: Covariance<'_>) -> Result<Vec<f64>> {
        Ok(self
            .covariance(kind)?
            .diagonal()
            .iter()
            .map(|x| x.max(0.).sqrt())
            .collect())
    }
}
