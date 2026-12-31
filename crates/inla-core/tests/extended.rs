use inla_core::*;

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-10, "{a} vs {b}");
}

#[test]
fn input_selection_and_missing() {
    let csv = "label,y\n\"x,z\",1\nabc,NaN\nc,\nd,NA\n";
    let json = r#"[{"y":1},{"y":"nan"},{"y":null},{}]"#;
    for t in [
        Table::csv(csv.as_bytes(), &["y"]).unwrap(),
        Table::json(json.as_bytes(), &["y"]).unwrap(),
    ] {
        assert_eq!(t.column("y").unwrap(), [Some(1.), None, None, None]);
    }
    for bad in ["a,a\n2,3", "a\ninf", "a\n1,2", "a\nfoo", "a\n"] {
        assert!(Table::csv(bad.as_bytes(), &[]).is_err());
    }
    assert!(Table::json(br#"[{"a":true}]"#.as_slice(), &[]).is_err());
}

#[test]
fn panel_matches_sparse_including_missing() -> Result<()> {
    for cols in [1, 3, 9, 49] {
        let n = 7;
        let y: Vec<_> = (0..n * cols)
            .map(|i| {
                if i % 4 == 0 {
                    f64::NAN
                } else {
                    (i as f64).sin()
                }
            })
            .collect();
        let w: Vec<_> = y
            .iter()
            .map(|x| if x.is_nan() { 0. } else { 1. + x.abs() })
            .collect();
        let q = ar1(n, -0.77, 2.)?;
        let panel = Panel::new(n, &y, &w, -0.77, 2.)?;
        let mut m = vec![0.; y.len()];
        let mut v = m.clone();
        panel.smooth(&mut m, &mut v)?;
        let m = panel.unpack(&m)?;
        let v = panel.unpack(&v)?;
        for i in (0..n * cols).step_by(n) {
            let obs: Vec<_> = (i..i + n)
                .map(|j| {
                    if w[j] == 0. {
                        Observation::Missing
                    } else {
                        Observation::Gaussian {
                            y: y[j],
                            precision: w[j],
                        }
                    }
                })
                .collect();
            let fit = Model::new(&q, &obs, Ordering::Amd)?.fit()?;
            for t in 0..n {
                close(m[i + t], fit.mean[t]);
                close(v[i + t], fit.variance[t]);
            }
        }
    }
    assert!(Panel::new(2, &[0., 1.], &[1., -1.], 0., 1.).is_err());
    Ok(())
}

#[test]
fn projection_and_leave_one_out() -> Result<()> {
    let pts = [[0., 0.], [1., 0.], [0., 1.]];
    assert!(projector(&pts, [0, 1, 2], [0.6, 0.6]).is_err());
    let q = Precision::new(3, (0..3).map(|i| (i, i, 1.)))?;
    let obs = [Measurement {
        terms: projector(&pts, [2, 1, 0], [0.25, 0.25])?,
        y: 2.,
        precision: 2.,
    }];
    let f = gaussian_projected(&q, &obs, Ordering::Amd)?;
    let s = 0.375 + 0.5;
    close(f.mean[0], 1. / s);
    close(f.variance[1], 1. - 0.0625 / s);
    close(f.fitted[0], 0.75 / s);
    close(f.fitted_variance[0], 0.375 * 0.5 / s);
    close(
        f.log_evidence,
        -0.5 * ((std::f64::consts::TAU * s).ln() + 4. / s),
    );
    close(f.log_cpo[0], f.log_evidence);
    let v = f.fitted_variance[0];
    let e = (2. - f.fitted[0]).powi(2);
    close(
        f.waic,
        (std::f64::consts::TAU * (0.5 + v)).ln() + e / (0.5 + v) + 8. * e * v + 4. * v * v,
    );
    let repeated = [
        Measurement {
            terms: vec![(0, 1.)],
            y: 2.,
            precision: 1.,
        },
        Measurement {
            terms: vec![(0, 1.)],
            y: 0.,
            precision: 2.,
        },
    ];
    let both = gaussian_projected(&q, &repeated, Ordering::Natural)?;
    let one = gaussian_projected(&q, &repeated[1..], Ordering::Natural)?;
    close(both.log_cpo[0], both.log_evidence - one.log_evidence);
    Ok(())
}

#[test]
fn likelihood_corrections() -> Result<()> {
    let q = Precision::new(1, [(0, 0, 1.)])?;
    let fit = |o| Model::new(&q, &[o], Ordering::Natural)?.fit();
    let sv = fit(Observation::LogVariance { y: -2., scale: 2. })?;
    close(sv.mode[0], 0.);
    close(sv.mean[0], 1. / 9.);
    close(sv.variance[0], 2. / 3.);
    for event in [false, true] {
        let a = fit(Observation::Survival { time: 1., event })?;
        let b = fit(Observation::Poisson {
            count: u32::from(event),
            exposure: 1.,
        })?;
        close(a.mean[0], b.mean[0]);
        close(a.mode[0].exp() + a.mode[0], u32::from(event) as f64);
    }
    assert!(fit(Observation::Survival {
        time: 0.,
        event: true
    })
    .is_err());
    assert!(fit(Observation::LogVariance { y: 0., scale: -1. }).is_err());
    assert!(fit(Observation::Gaussian {
        y: f64::MAX,
        precision: 2.
    })
    .is_err());
    assert!(Precision::new(1, [(0, 0, f64::MAX); 2]).is_err());
    Ok(())
}

#[test]
fn quadrature_and_pc_correlation() -> Result<()> {
    let grid = integrate_1d([-8., 8.], 1e-9, 256, |x| {
        Ok((
            Posterior {
                mode: vec![x],
                mean: vec![x],
                variance: vec![2.],
                log_evidence: 1000.,
            },
            -x * x / 2.,
        ))
    })?;
    close(grid.log_mass, 1000. + std::f64::consts::TAU.ln() / 2.);
    close(grid.mixture.mean[0], 0.);
    close(grid.mixture.variance[0], 3.);
    assert!(grid.edge_ratio < 1e-12);
    let u = 0.7;
    close(pc_ar1(u, u, 0.1)?, pc_ar1(-u, u, 0.1)?);
    let mut mass = 0.;
    for i in 0..100000 {
        mass += 2. * pc_ar1((i as f64 + 0.5) * u / 1e5, u, 0.1)?.exp() * u / 1e5;
    }
    close(mass, 0.9);
    Ok(())
}

#[test]
fn constrained_space_product() -> Result<()> {
    let space = bym2(2, &[(0, 1)], 2., 0.6)?;
    let time = ar1(3, 0.5, 1.)?;
    let q = kronecker(&time, &space)?;
    let analysis = q.analyze(Ordering::Amd)?;
    let f = analysis.factor(&[0.; 12])?;
    let mut e = [0.; 12];
    e[0] = 1.;
    let col = f.solve(&e);
    close(col[4], 0.25);
    close(col[9], -0.075);
    assert!(kronecker(&rw2(4, 1., 0., 0.)?, &space).is_err());
    Ok(())
}

#[test]
fn sandwich_and_rank() -> Result<()> {
    use Covariance::*;
    let y = [1., 2., 4., 5.];
    let r = Regression::fit(&[1.; 8], &y, None)?;
    assert_eq!(r.rank, 1);
    close(r.coefficients[0], 1.5);
    close(r.coefficients[1], 1.5);
    let fit = Regression::fit(&[1.; 4], &y, None)?;
    let ids = &[1, 1, 2, 2];
    for (method, expected) in [
        (Hc0, 10. / 16.),
        (Hc1, 10. / 12.),
        (Hc2, 10. / 12.),
        (Hc3, 10. / 9.),
        (Hac(1), 13. / 16.),
        (Crv1(ids), 2.25),
        (Crv2(ids), 2.25),
        (Crv3(ids), 2.25),
    ] {
        close(fit.covariance(method)?[(0, 0)], expected)
    }
    let wild = || {
        fit.covariance(Wild {
            draws: 20000,
            seed: 42,
        })
    };
    let var = wild()?[(0, 0)];
    close(wild()?[(0, 0)], var);
    assert!((var - 0.625).abs() < 0.02);
    assert!(fit.covariance(Crv1(&[1; 4])).is_err());
    assert!(fit.covariance(Hac(4)).is_err());
    let unit = Regression::fit(&[1., 1., 1., 0., 1., 0., 1., 0.], &y, None)?;
    assert!(unit.covariance(Hc3).is_err());
    assert!(unit.covariance(Crv2(ids)).is_err());
    Ok(())
}

#[test]
fn lag_weights_and_dates() -> TableResult<()> {
    let t = Table::csv("date,x\n1,0.01\n2,NA\n3,0.04\n4,0.01".as_bytes(), &[])?;
    let panel = Panel::lag_weighted(&t, 0., 1., 100.)?;
    let mut m = [0.; 4];
    let mut v = [0.; 4];
    panel.smooth(&mut m, &mut v)?;
    for (a, b) in m.into_iter().zip([0.5, 0., 2., 1. / 18.]) {
        close(a, b);
    }
    close(v[1], 1.);
    let repeated = Table::csv("date,x\n1,0.01\n1,0".as_bytes(), &[])?;
    assert!(Panel::lag_weighted(&repeated, 0., 1., 100.).is_err());
    Ok(())
}

#[test]
fn invalid_numerics() {
    assert!(pc_precision(f64::NAN, 1., 0.1).is_err());
    assert!(pc_matern(0., 0., (1., 0.), (1., 0.2)).is_err());
    assert!(pc_ar1(1., 0.5, 0.1).is_err());
    assert!(chain_variances(&mut [f64::from_bits(1)], &mut []).is_err());
    assert!(Panel::new(2, &[0., 0.], &[0., 0.], 0.5, 1e300).is_err());
    assert!(integrate_1d([2., 1.], 0.1, 32, |_| unreachable!()).is_err());
}
