use std::{hint::black_box, time::Instant};
fn main() {
    let n = 100_000;
    let d: Vec<_> = (0..n).map(|i| 2.125 + (i % 17) as f64 / 64.).collect();
    let e = vec![-1.; n - 1];
    let mut x = d.clone();
    let mut y = e.clone();
    for run in 0..12 {
        x.copy_from_slice(&d);
        y.copy_from_slice(&e);
        let start = Instant::now();
        inla_core::chain_variances(black_box(&mut x), black_box(&mut y)).unwrap();
        black_box(&x);
        let elapsed = start.elapsed().as_nanos();
        if run >= 3 {
            println!("{} {:.17e}", elapsed, x.iter().sum::<f64>())
        }
    }
}
