use crate::Result;
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub enum Ordering {
    Natural,
    Amd,
    Metis,
}

#[derive(Clone)]
pub(crate) struct Constraint {
    pub pin: usize,
    pub terms: Vec<(usize, f64)>,
}
impl Constraint {
    pub fn sum(indices: std::ops::Range<usize>) -> Self {
        let a = 1. / (indices.len() as f64).sqrt();
        Self {
            pin: indices.start,
            terms: indices.map(|i| (i, a)).collect(),
        }
    }
}
#[derive(Clone)]
pub struct Precision {
    pub(crate) cols: Vec<Vec<(usize, f64)>>,
    pub(crate) constraints: Vec<Constraint>,
}
impl Precision {
    /// Each triplet contributes once to a symmetric entry. Duplicates add.
    pub fn new(n: usize, entries: impl IntoIterator<Item = (usize, usize, f64)>) -> Result<Self> {
        if n == 0 || n > i32::MAX as usize {
            return Err("invalid dimension");
        }
        let mut cols = vec![BTreeMap::new(); n];
        for (i, j, v) in entries {
            if i >= n || j >= n || !v.is_finite() {
                return Err("invalid precision entry");
            }
            let value = cols[i.min(j)].entry(i.max(j)).or_insert(0.);
            *value += v;
            if !value.is_finite() {
                return Err("precision overflow");
            }
        }
        Ok(Self {
            cols: cols
                .into_iter()
                .map(|c| c.into_iter().filter(|e| e.1 != 0.).collect())
                .collect(),
            constraints: vec![],
        })
    }
    pub fn dimension(&self) -> usize {
        self.cols.len()
    }
    pub fn multiply(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.dimension());
        assert_eq!(y.len(), x.len());
        y.fill(0.);
        for (j, c) in self.cols.iter().enumerate() {
            for &(i, v) in c {
                y[i] += v * x[j];
                if i != j {
                    y[j] += v * x[i]
                }
            }
        }
    }
    pub fn analyze(&self, order: Ordering) -> Result<Analysis> {
        let n = self.dimension();
        let mut inv: Vec<usize> = (0..n).collect();
        if !matches!(order, Ordering::Natural) {
            let mut graph = vec![vec![]; n];
            for (j, c) in self.cols.iter().enumerate() {
                for &(i, _) in c {
                    if i != j {
                        graph[i].push(j);
                        graph[j].push(i)
                    }
                }
            }
            let mut p = vec![0i32];
            let mut a = Vec::new();
            for c in graph {
                a.extend(c.into_iter().map(|i| i as i32));
                p.push(i32::try_from(a.len()).map_err(|_| "graph too large")?)
            }
            if !a.is_empty() {
                match order {
                    Ordering::Natural => (),
                    Ordering::Amd => {
                        inv = amd::order(n as i32, &p, &a, &amd::Control::default())
                            .map_err(|_| "AMD failed")?
                            .1
                            .into_iter()
                            .map(|x| x as usize)
                            .collect()
                    }
                    Ordering::Metis => {
                        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
                        let _guard = LOCK.lock().map_err(|_| "METIS lock")?;
                        let mut perm = vec![0; n];
                        let mut ip = vec![0; n];
                        let null = std::ptr::null_mut();
                        // Symmetric zero-based CSR, n+1 offsets, two disjoint n-element outputs.
                        if unsafe {
                            metis_sys::METIS_NodeND(
                                &mut (n as i32),
                                p.as_mut_ptr(),
                                a.as_mut_ptr(),
                                null,
                                null,
                                perm.as_mut_ptr(),
                                ip.as_mut_ptr(),
                            )
                        } != 1
                        {
                            return Err("METIS failed");
                        }
                        inv = ip.into_iter().map(|x| x as usize).collect();
                    }
                }
            }
        }
        let mut upper = vec![vec![]; n];
        for (j, c) in self.cols.iter().enumerate() {
            for &(i, v) in c {
                let (r, s) = (inv[i], inv[j]);
                upper[r.max(s)].push((r.min(s), v));
            }
        }
        let mut rows: Vec<Vec<usize>> = (0..n).map(|j| vec![j]).collect();
        let mut parent = vec![n; n];
        let mut seen = vec![n; n];
        for (k, c) in upper.iter().enumerate() {
            for &(mut i, _) in c {
                while i < k && seen[i] != k {
                    seen[i] = k;
                    rows[i].push(k);
                    if parent[i] == n {
                        parent[i] = k
                    }
                    i = parent[i];
                }
            }
        }
        let mut ptr = vec![0];
        let mut row = vec![];
        let mut blocks = vec![0];
        for j in 0..n {
            row.extend_from_slice(&rows[j]);
            ptr.push(row.len());
            if j + 1 == n
                || parent[j] != j + 1
                || rows[j].len() != rows[j + 1].len() + 1
                || j + 1 - blocks.last().unwrap() >= 32
            {
                blocks.push(j + 1)
            }
        }
        let mut base = vec![0.; row.len()];
        for (i, c) in upper.iter().enumerate() {
            for &(j, v) in c {
                base[ptr[j] + rows[j].binary_search(&i).unwrap()] = v;
            }
        }
        Ok(Analysis {
            ptr,
            row,
            base,
            blocks,
            inv,
            constraints: self.constraints.clone(),
        })
    }
}

pub struct Analysis {
    ptr: Vec<usize>,
    row: Vec<usize>,
    base: Vec<f64>,
    blocks: Vec<usize>,
    inv: Vec<usize>,
    constraints: Vec<Constraint>,
}
pub struct Factor<'a> {
    s: &'a Analysis,
    pub(crate) l: Vec<f64>,
    corrections: Vec<(Vec<f64>, f64)>,
    logdet: f64,
}
impl Analysis {
    pub fn factor(&self, diag: &[f64]) -> Result<Factor<'_>> {
        self.factor_in(diag, Vec::new())
    }
    pub(crate) fn factor_in(&self, diag: &[f64], mut l: Vec<f64>) -> Result<Factor<'_>> {
        let n = self.inv.len();
        if diag.len() != n {
            return Err("diagonal length");
        }
        l.clone_from(&self.base);
        let p = &self.ptr;
        let r = &self.row;
        for (i, &v) in diag.iter().enumerate() {
            l[p[self.inv[i]]] += v;
        }
        for c in &self.constraints {
            l[p[self.inv[c.pin]]] += 1.;
        }
        let mut logdet = 0.;
        // Factor each contiguous trapezoidal panel, then apply its rank-b Schur update.
        for w in self.blocks.windows(2) {
            let (b, e) = (w[0], w[1]);
            for j in b..e {
                for k in b..j {
                    let start = p[k] + j - k;
                    let v = l[start];
                    for t in 0..p[j + 1] - p[j] {
                        l[p[j] + t] -= v * l[start + t];
                    }
                }
                let d = l[p[j]].sqrt();
                if !(d > 0. && d.is_finite()) {
                    return Err("precision is not positive definite");
                }
                logdet += 2. * d.ln();
                l[p[j]] = d;
                for x in &mut l[p[j] + 1..p[j + 1]] {
                    *x /= d;
                }
            }
            let tail = &r[p[b] + e - b..p[b + 1]];
            for (t, &j) in tail.iter().enumerate() {
                let mut dst = p[j];
                for (u, &i) in tail.iter().enumerate().skip(t) {
                    while r[dst] < i {
                        dst += 1;
                    }
                    let mut sum = 0.;
                    for (k, &pos) in p.iter().enumerate().take(e).skip(b) {
                        let off = pos + e - k;
                        sum += l[off + t] * l[off + u];
                    }
                    l[dst] -= sum;
                }
            }
        }
        let mut f = Factor {
            s: self,
            l,
            logdet,
            corrections: vec![],
        };
        // Condition the pinned system on orthonormal constraint directions, then remove each pin.
        if self.constraints.is_empty() {
            return Ok(f);
        }
        let mut rhs = vec![0.; n];
        for c in &self.constraints {
            for &(i, a) in &c.terms {
                rhs[i] = a;
            }
            let z = f.solve(&rhs);
            let d = dot(&rhs, &z);
            if d <= 0. || !d.is_finite() {
                return Err("invalid constraint");
            }
            f.logdet += d.ln();
            f.corrections.push((z, -1. / d));
            for &(i, _) in &c.terms {
                rhs[i] = 0.;
            }
        }
        for c in &self.constraints {
            rhs[c.pin] = 1.;
            let z = f.solve(&rhs);
            rhs[c.pin] = 0.;
            let d = 1. - z[c.pin];
            if d <= 0. || !d.is_finite() {
                return Err("singular constrained model");
            }
            f.logdet += d.ln();
            f.corrections.push((z, 1. / d));
        }
        Ok(f)
    }
}
pub(crate) fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
impl Factor<'_> {
    pub fn logdet(&self) -> f64 {
        self.logdet
    }
    pub fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let mut out = vec![0.; rhs.len()];
        self.solve_into(rhs, &mut out, &mut vec![0.; rhs.len()]);
        out
    }
    /// Allocation-free solve. All three vectors must match the factor dimension.
    pub fn solve_into(&self, rhs: &[f64], out: &mut [f64], x: &mut [f64]) {
        let s = self.s;
        let n = s.inv.len();
        assert_eq!(n, rhs.len());
        assert_eq!(n, out.len());
        assert_eq!(n, x.len());
        for (i, &j) in s.inv.iter().enumerate() {
            x[j] = rhs[i];
        }
        for j in 0..n {
            x[j] /= self.l[s.ptr[j]];
            for k in s.ptr[j] + 1..s.ptr[j + 1] {
                x[s.row[k]] -= self.l[k] * x[j];
            }
        }
        for j in (0..n).rev() {
            for k in s.ptr[j] + 1..s.ptr[j + 1] {
                x[j] -= self.l[k] * x[s.row[k]];
            }
            x[j] /= self.l[s.ptr[j]];
        }
        for (y, &j) in out.iter_mut().zip(&s.inv) {
            *y = x[j];
        }
        for (z, a) in &self.corrections {
            let v = dot(z, rhs) * a;
            for (y, t) in out.iter_mut().zip(z) {
                *y += v * t;
            }
        }
    }
    pub fn variances(&self) -> Vec<f64> {
        let s = self.s;
        let p = &s.ptr;
        let r = &s.row;
        let n = s.inv.len();
        let mut z = vec![0.; r.len()];
        for j in (0..n).rev() {
            let start = p[j];
            let end = p[j + 1];
            let d = self.l[start];
            for t in start + 1..end {
                let mut at = p[r[t]];
                for u in t..end {
                    while r[at] < r[u] {
                        at += 1;
                    }
                    z[t] -= self.l[u] * z[at];
                    if t != u {
                        z[u] -= self.l[t] * z[at];
                    }
                }
            }
            let mut v = 1. / d;
            for (t, x) in z.iter_mut().enumerate().take(end).skip(start + 1) {
                *x /= d;
                v -= self.l[t] * *x;
            }
            z[start] = v / d;
        }
        let mut out: Vec<_> = s.inv.iter().map(|&j| z[p[j]]).collect();
        for (z, a) in &self.corrections {
            for (v, t) in out.iter_mut().zip(z) {
                *v += a * t * t;
            }
        }
        out
    }
}

/// In-place tridiagonal LDL and Takahashi recurrence. On return the diagonal
/// contains variances and the subdiagonal contains unit-lower multipliers.
pub fn chain_variances(diag: &mut [f64], sub: &mut [f64]) -> Result<()> {
    if diag.len() != sub.len() + 1 {
        return Err("invalid chain lengths");
    }
    let (first, tail) = diag.split_first_mut().unwrap();
    let mut d = *first;
    for (x, e) in tail.iter_mut().zip(sub.iter_mut()) {
        if d <= 0. || !d.is_finite() {
            return Err("invalid pivot");
        }
        let a = *e / d;
        d = *x - a * *e;
        *e = a;
        *x = d;
    }
    if d <= 0. || !d.is_finite() {
        return Err("invalid pivot");
    }
    let (last, head) = diag.split_last_mut().unwrap();
    let mut v = 1. / d;
    if !v.is_finite() {
        return Err("variance overflow");
    }
    *last = v;
    for (x, &a) in head.iter_mut().zip(sub.iter()).rev() {
        v = 1. / *x + a * a * v;
        if !v.is_finite() {
            return Err("variance overflow");
        }
        *x = v;
    }
    Ok(())
}
