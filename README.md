# inla-rs

Deterministic inference for latent Gaussian models in Rust. Fit a sparse precision matrix with nodewise likelihoods, combine conditional posteriors over hyperparameters, or smooth independent AR(1) series in batches.

## Daily industry returns

The [Fama–French extract](data/MANIFEST.md) covers 6,748 trading dates from January 2000 through October 2026. The panel below uses all 330,652 observations across 49 industries. Each row shows one industry's worst day alongside its full-sample average. All return and SD columns are in percentage points per trading day.

<!-- empirical -->

| Industry | Average return | Worst date | Return | Smoothed mean | Posterior SD |
|---|---:|---|---:|---:|---:|
| Banks | 0.0440 | 2009-01-20 | -16.96 | -0.2765 | 0.1889 |
| Oil | 0.0530 | 2020-03-09 | -19.89 | -0.3204 | 0.1886 |
| Softw | 0.0410 | 2020-03-16 | -12.96 | 0.1642 | 0.1876 |
| Food | 0.0315 | 2020-03-12 | -8.74 | -0.0447 | 0.1839 |

The Banks volatility fit peaked on **2008-09-29**. The posterior geometric mean of daily conditional SD reached **7.371%**. The 513-node grid gave posterior mean precision 0.91850.

<!-- empirical -->

Two models answer different questions.

* **Daily mean.** For each industry, multiply decimal returns by 100 to obtain y. The latent mean x has a stationary AR(1) prior with ρ = 0.95 and marginal precision 25. The Gaussian observation variance is 1 + y² on the preceding trading day, initialized at 1. This discounts observations after large moves. Posterior SD describes uncertainty about x. The smoother uses future observations too, so the positive Softw mean on its worst day cannot be read as a trading forecast.
* **Daily volatility.** For Banks alone, the conditional return has zero mean and SD 0.01 exp(x/2) in decimal units. The log variance multiplier x follows an AR(1) with ρ = 0.98. Integrate log precision with the PC prior P(SD of x > 1) = 0.05. The geometric SD above uses exp(E[x]/2) in percentage points. Both specifications are illustrative and their fixed settings were chosen before fitting.

## Run locally

Use stable Rust, Cargo and a C compiler for vendored METIS. From the workspace root run

```sh
cargo build --release --locked
file=data/ff49_daily_2000_2026.csv.gz
cli=target/release/inla-cli
"$cli" panel "$file" 0.95 25 100 > target/industry.csv
"$cli" series "$file" Banks sv 0.98 pc 0.01 > target/banks.csv 2> target/grid.json
"$cli" series "$file" Oil gaussian 0.9 10000 0.01 > target/oil.csv
"$cli" regress "$file" Banks Oil,Food hc3
"$cli" regress "$file" Banks Oil,Food hac 5
printf '2 3\n0 0 2\n1 0 -1\n1 1 2\ng 1 1\n-\n' | "$cli" amd
```

`Table::read` accepts headered CSV or a JSON array of objects, optionally gzip compressed. Select columns by name to leave unrelated text fields unread as numbers. Empty cells, NA, N/A, NaN, a single dot, null and absent JSON fields count as missing. Quote NaN in JSON. Other malformed or infinite values in selected columns fail.

* `panel FILE RHO TAU MULTIPLIER` applies the lag-weighted model to every column except the strictly increasing numeric `date`. A missing observation resets the next lag to zero. Output is a long CSV of series, date, mean and variance.
* `series FILE COLUMN gaussian|sv RHO TAU|pc SCALE` preserves row order and predicts across gaps. SCALE is the Gaussian observation SD or the SV baseline SD. A number fixes the stationary precision. The `pc` option refines a trapezoidal grid on log precision [−10, 18] up to 512 intervals with tolerance 1e−5. It writes nodes, weights and endpoint density ratio to stderr. Inspect the ratio for truncation. Use `integrate_1d` to change bounds, controls or the log prior.
* `regress FILE Y X1,X2 METHOD [ARG]` adds an intercept and drops incomplete rows. Output JSON includes rank, minimum-norm SVD coefficients, maximum leverage and standard errors. Options are `classical`, `hc0` through `hc3`, `hac LAGS` (Bartlett, no finite sample correction), `crv1 ID` (degrees-of-freedom corrected), `crv2 ID` (identity working covariance), `crv3 ID` (centered delete-cluster jackknife) and `wild DRAWS` (Rademacher, seed 42). ID names an integer column. HAC uses the retained row order. These are separate OLS diagnostics. With aliases the covariance refers to the minimum-norm solution and individual aliased effects are unidentified.

For the sparse stdin interface the header gives the number of nodes and triplets. Each zero-based `row column value` contributes once to a symmetric entry. Supply one triangle only. Duplicates add. Follow with one observation per node, in index order.

| Input | Likelihood |
|---|---|
| `g y precision` | Gaussian with mean x |
| `p count exposure` | Poisson with mean exposure × exp(x) |
| `b successes trials` | Binomial with logit x |
| `sv y scale` | Gaussian with mean zero and variance scale² exp(x) |
| `s time event` | Exponential hazard exp(x), positive follow-up, event 1 or right censoring 0 |
| `-` | Missing |

Choose `amd` (default), `metis` or `natural`. CSV columns are mode, corrected mean and Gaussian variance. The example gives means (0.4, 0.2) and variances (0.4, 0.6).

## Library

Add `inla-core = { path = "crates/inla-core" }` from the repository root, adjusting the path for your project.

```rust
use inla_core::{ar1, integrate, pc_precision, Model, Observation, Ordering, Result};

fn posterior(obs: &[Observation], log_precision: &[f64]) -> Result<Vec<f64>> {
    let mut nodes = Vec::new();
    for &theta in log_precision {
        let q = ar1(obs.len(), 0.75, theta.exp())?;
        let model = Model::new(&q, obs, Ordering::Amd)?;
        nodes.push((model.fit()?, pc_precision(theta, 1.0, 0.05)?));
    }
    Ok(integrate(&nodes)?.mean)
}
```

This example uses equal quadrature weights. On an irregular grid add the log cell volume to the log prior. Keep the observations and latent coordinates fixed across nodes.

## Computation

* `Precision::analyze` orders the graph and finds symbolic fill by elimination-tree reach. `Analysis::factor` reuses that pattern for diagonal changes. A right-looking supernodal Cholesky factorization updates the trailing matrix in panels. Takahashi recursion evaluates inverse entries on the filled pattern. The returned diagonal is exact up to floating-point error for the factored Gaussian system.
* For log likelihood ℓ and prior precision Q, damped Newton steps maximize F(x) = ℓ(x) − xᵀQx/2. At the mode m, H = Q − diag(ℓ″) and V = H⁻¹. The mean correction is V(ℓ‴ ⊙ diag V)/2. Log evidence is F(m) + (log det Q − log det H)/2, omitting data constants. `integrate` normalizes log weights and includes between-node variance.
* `Model::marginal` fixes one coordinate, reoptimizes the others and applies the conditional determinant correction using det(H) Vᵢᵢ. `simplified_marginal` uses a local cubic log-density expansion with a linear conditional determinant correction. Both return unnormalized log values. Use the cubic only near the mode.
* `bym2` builds joint coordinates for total effects followed by structured effects. The total is (√(1−φ) v + √φ u)/√τ with independent standard Gaussian v. Each connected ICAR component u has zero sum and unit geometric mean marginal variance. Islands use independent effects only. Supply observations for the first n coordinates and pad with missing values to `dimension()`. The supported mixing interval is 0 ≤ φ < 1.
* `matern` uses linear triangles, lumped mass C and stiffness G in two dimensions. For smoothness 1, κ² = 8/range² and Q = (κ²C + G) C⁻¹ (κ²C + G)/(4πκ²σ²). Range uses the mesh coordinate unit. Finite boundaries affect marginal variances.
* `kronecker(time, space)` orders space fastest. At most one factor can have intrinsic constraints. `ar1` takes stationary marginal precision. `rw2` penalizes second differences and accepts positive initial level and slope precisions or two zeros for orthogonality to constant and linear trends.
* `pc_precision` calibrates P(σ > u) = α using exponential rate −log(α)/u. `pc_matern` also assigns an exponential law to inverse range calibrated by P(range < r). Both include log-coordinate Jacobians. `pc_ar1` is a symmetric PC prior on ρ with base zero and P(|ρ| > u) = α.

Method references include [Rue, Martino and Chopin](https://academic.oup.com/jrsssb/article-abstract/71/2/319/7092907), [Lindgren, Rue and Lindström](https://doi.org/10.1111/j.1467-9868.2011.00777.x) and [Simpson et al.](https://doi.org/10.1214/16-STS576).

For measurements inside triangles, use `projector` with the containing face to construct a `Measurement`. `gaussian_projected` assembles Q + AᵀWA and returns normalized log evidence, latent and fitted moments, pointwise leave-one-out log predictive densities and WAIC. Each projected variance costs another solve. `Model::fit` takes a faster direct route for nodewise Gaussian data and omits data constants as described above.

## Same-host benchmark

<!-- timings -->

Measured on Apple M4 (10 logical CPUs) on 2026-12-31 UTC.

| Engine | Median ms | Time / Rust | Max mean error | Max variance error | Mean sum error | Variance sum error |
|---|---:|---:|---:|---:|---:|---:|
| Rust | 0.084750 | 1.000× | 0 | 0 | 0 | 0 |
| Clang C | 0.155000 | 1.829× | 0 | 0 | 0 | 0 |
| Python / SciPy | 5.262792 | 62.098× | 9.88098e-15 | 5.34295e-16 | 6.00267e-11 | 4.54747e-11 |
| Base R | 22.675037 | 267.552× | 0 | 0 | 0 | 0 |

Rust mean sum `7087.671283699021`, variance sum `9596.315034211953`. All errors are absolute differences from Rust.

<!-- timings -->

[Raw runs, versions, flags, checksums and validation errors](benchmarks/results.json) cover three warmups and nine timed calls per engine. The timed work starts with the posterior diagonal, common off-diagonal and right-hand side. It factors, solves and computes every marginal variance for the full panel. Process startup, parsing, input preparation, output reordering and checksums are outside the timers. Each final output is compared element by element, and both sums must also agree to 1e−10 absolute error.

Rust and Clang use four workers including the calling thread, time-major tiles and separate arrays. Worker creation and joins are timed. Rust carries rows in fixed-width registers where possible. Clang uses `-O3 -mcpu=native -ffp-contract=off` on Apple silicon and Rust uses native CPU targeting, optimization level 3, fat LTO and one codegen unit. SciPy uses LAPACK tridiagonal LDL and solve with zero links between industries, then an upper band solve for selected inversion. Base R vectorizes over industries. BLAS and OpenMP are limited to one thread. Ratios include differences in parallelism, memory traffic and implementation. They apply only to this kernel. R-INLA was unavailable on the measured host.

## Verification and limits

`./scripts/verify.sh` runs local formatting, lint, release builds, tests, numerical comparisons and benchmarks. Install rustfmt, Clippy, Clang and Python 3.11+ with NumPy, SciPy and statsmodels. The script prefers `/tmp/sota-venv/bin/python`, then `python3`, with a `PYTHON` override. It includes R when `Rscript` is available. It replaces the JSON receipt. Run `python3 benchmarks/report.py` to refresh these tables. See the [codebase ledger](docs/CODEBASE_LEDGER.md) for checks and scope.

There is no R formula interface, automatic triangulation, general non-Gaussian design matrix or automatic multidimensional search. The survival likelihood assumes a constant hazard per observation. Strong skew can impair Laplace estimates, and narrow peaks may escape a coarse grid. The one-dimensional integrator retains conditional posteriors in memory. Sparse fill is graph dependent and each intrinsic constraint stores two dense correction vectors. The panel assumes independent industries and equally spaced trading steps.

MIT license for code. See the data manifest for attribution.
