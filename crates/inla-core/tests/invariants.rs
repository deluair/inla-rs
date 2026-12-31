use inla_core::*;
fn close(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-9 * (1. + y.abs()), "{x} != {y}")
}
#[test]
fn chain_and_general_agree() -> Result<()> {
    let n = 10000;
    let q = ar1(n, 0.75, 2.)?;
    let mut d = vec![2. * 1.5625 / 0.4375; n];
    d[0] = 2. / 0.4375;
    d[n - 1] = d[0];
    chain_variances(&mut d, &mut vec![-1.5 / 0.4375; n - 1])?;
    for v in q
        .analyze(Ordering::Amd)?
        .factor(&vec![0.; n])?
        .variances()
        .iter()
        .zip(d)
    {
        close(*v.0, v.1);
        close(v.1, 0.5)
    }
    Ok(())
}
#[test]
fn bym_components() -> Result<()> {
    let q = bym2(5, &[(0, 1), (2, 3)], 2., 0.6)?;
    let s = q.analyze(Ordering::Metis)?;
    let f = s.factor(&[0.; 9])?;
    for &v in &f.variances()[..5] {
        close(v, 0.5)
    }
    let mut e = [0.; 9];
    e[0] = 1.;
    let z = f.solve(&e);
    close(z[1], -0.3);
    close(z[2], 0.);
    close(z[5] + z[6], 0.);
    close(f.logdet(), 4. * 5f64.ln() + 2f64.ln() - 2. * 2f64.ln());
    Ok(())
}
#[test]
fn rw2_constraints_and_products() -> Result<()> {
    let s = ar1(2, 0.5, 1.)?;
    let t = rw2(3, 1., 0., 0.)?;
    let q = kronecker(&t, &s)?;
    let a = q.analyze(Ordering::Amd)?;
    let f = a.factor(&[0.; 6])?;
    let x = f.solve(&[1., 0., 0., 0., 0., 0.]);
    for (v, w) in x.iter().zip([1., 0.5, -2., -1., 1., 0.5]) {
        close(*v, w / 36.)
    }
    close(f.logdet(), (36f64 / 0.75).ln());
    let p = kronecker(&rw2(4, 2., 1., 1.)?, &s)?;
    let v = p.analyze(Ordering::Natural)?.factor(&[0.; 8])?.variances();
    close(v[6], 1. + 9. + 2.5);
    Ok(())
}
#[test]
fn fem_constant_and_orientation() -> Result<()> {
    let pts = [[0., 0.], [1., 0.], [0., 1.]];
    for face in [[0, 1, 2], [2, 1, 0]] {
        let q = matern(&pts, &[face], 2., 1.)?;
        let mut y = [0.; 3];
        q.multiply(&[1.; 3], &mut y);
        for v in y {
            close(v, 1. / (12. * std::f64::consts::PI))
        }
        q.multiply(&[0., 1., -1.], &mut y);
        close(y[1], 25. / (48. * std::f64::consts::PI));
    }
    assert!(matern(&pts, &[[0, 0, 1]], 1., 1.).is_err());
    Ok(())
}
#[test]
fn laplace_and_quadrature() -> Result<()> {
    let q = Precision::new(1, [(0, 0, 1.)])?;
    let model = Model::new(
        &q,
        &[Observation::Gaussian {
            y: 2.,
            precision: 1.,
        }],
        Ordering::Amd,
    )?;
    let fit = model.fit()?;
    close(fit.log_evidence, -1. - 0.5 * 2f64.ln());
    close(fit.mean[0], 1.);
    let g = model.marginal(0, &[1., 2.])?;
    close(g[0] - g[1], 1.);
    let other = Model::new(
        &q,
        &[Observation::Gaussian {
            y: -2.,
            precision: 1.,
        }],
        Ordering::Amd,
    )?
    .fit()?;
    let mix = integrate(&[(fit, 0.), (other, 0.)])?;
    close(mix.mean[0], 0.);
    close(mix.variance[0], 1.5);
    let poisson = Model::new(
        &q,
        &[Observation::Poisson {
            count: 1,
            exposure: 1.,
        }],
        Ordering::Natural,
    )?;
    let grid = poisson.marginal(0, &[0., 1.])?;
    close(grid[1] - grid[0], 1.5 - std::f64::consts::E);
    close(poisson.fit()?.mean[0], -0.125);
    close(poisson.simplified_marginal(0, &[1.])?[0], -1. - 1. / 6.);
    Ok(())
}
#[test]
fn pc_jacobians() -> Result<()> {
    let a = (-1f64).exp();
    close(pc_precision(0., 1., a)?.exp(), a / 2.);
    close(pc_matern(0., 0., (1., a), (1., a))?.exp(), a * a);
    assert!(pc_precision(0., 1., 1.).is_err());
    Ok(())
}

#[test]
fn spatial_grid_spectrum() -> Result<()> {
    let m = 100;
    let n = m * m;
    let mut entries = Vec::with_capacity(3 * n);
    for i in 0..n {
        entries.push((i, i, 4.25));
        if i % m != 0 {
            entries.push((i, i - 1, -1.));
        }
        if i >= m {
            entries.push((i, i - m, -1.));
        }
    }
    let q = Precision::new(n, entries)?;
    let a = q.analyze(Ordering::Metis)?;
    let f = a.factor(&vec![0.; n])?;
    let eigen: Vec<_> = (1..=m)
        .map(|j| 2. * (std::f64::consts::PI * j as f64 / (m + 1) as f64).cos())
        .collect();
    let (mut trace, mut logdet) = (0., 0.);
    for u in &eigen {
        for v in &eigen {
            let d = 4.25 - u - v;
            trace += 1. / d;
            logdet += d.ln();
        }
    }
    close(f.variances().iter().sum(), trace);
    close(f.logdet(), logdet);
    Ok(())
}
