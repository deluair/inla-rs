# inla-rs

Deterministic Bayesian inference for zero-mean latent Gaussian fields. The Rust library accepts sparse precision matrices and nodewise Gaussian, Poisson, binomial or missing observations. The CLI reads the same model from standard input.

## Build and run

Use stable Rust and a C compiler for vendored METIS. Local verification also uses rustfmt, Clippy, Clang and uv.

```sh
cargo build --release --locked
printf '2 3\n0 0 2\n1 0 -1\n1 1 2\ng 1 1\n-\n' | target/release/inla-cli amd
scripts/verify.sh
```

The header gives the number of nodes and triplets. Each zero-based `row column value` contributes once to a symmetric entry. Supply one triangle only. Duplicates add. Follow with one observation per node, in index order.

| Input | Likelihood |
|---|---|
| `g y precision` | Gaussian with mean x |
| `p count exposure` | Poisson with mean exposure × exp(x) |
| `b successes trials` | Binomial with logit x |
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
* `kronecker(time, space)` orders space fastest. `ar1` takes stationary marginal precision. `rw2` penalizes second differences and accepts positive initial level and slope precisions or two zeros for orthogonality to constant and linear trends.
* `pc_precision` calibrates P(σ > u) = α using exponential rate −log(α)/u. `pc_matern` also assigns an exponential law to inverse range calibrated by P(range < r). Both include log-coordinate Jacobians.

Method references include [Rue, Martino and Chopin](https://academic.oup.com/jrsssb/article-abstract/71/2/319/7092907), [Lindgren, Rue and Lindström](https://doi.org/10.1111/j.1467-9868.2011.00777.x) and [Simpson et al.](https://doi.org/10.1214/16-STS576).

## Kernel benchmark

[Raw samples, checksums and toolchains](benchmarks/results.json), Apple M5 Max. The kernel factors a 100,000-node tridiagonal precision and computes all marginal variances. The diagonal is 2.125 + (i mod 17)/64 and the off-diagonal is −1. Each implementation runs three warmups and nine timed iterations in process. Input reset, startup and checksum reduction are outside the timer.

| Implementation | Median (µs) | Time / Rust |
|---|---:|---:|
| Rust release | 487.000 | 1.000× |
| Clang -O3 | 486.000 | 0.998× |
| SciPy LAPACK and banded solve | 1,283.708 | 2.636× |

All ordered variance sums equaled 99373.93518684748. This measures the specialized chain kernel. General spatial factorization and end-to-end posterior integration have different costs. Running verification replaces the JSON with measurements from your machine.

## Scope

Callers provide triangulation, hyperparameter grids and prior weights. The library has no R formula interface or automatic grid search. Likelihoods act directly on latent coordinates. Gaussian variances and corrected means can be inaccurate for strongly skewed posteriors. Sparse fill depends on graph structure. Each exact constraint stores two dense correction vectors, so intrinsic space-time models with many constraints can require substantial memory. Use an unconstrained spatial factor in Kronecker products.

MIT licensed. Verification runs locally.
