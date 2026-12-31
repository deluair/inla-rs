# Codebase ledger

## Local verification on 2026-12-31

[Verification](../scripts/verify.sh) passed with 16 Rust integration tests on Apple M4. The [receipt](../benchmarks/results.json) records runtime versions, native flags, data hashes, raw timing samples and maximum errors. The script rejects hosted workflows and tracked runner artifacts. No Actions workflows are required.

| Component | Implementation and evidence |
|---|---|
| [Tables](../crates/inla-core/src/table.rs) | CSV records stream into selected numeric columns. JSON objects are materialized before selection. Gzip, quoted fields, unknown columns, nonfinite values and missing data have explicit handling. The [manifest](../data/MANIFEST.md) pins compressed and decompressed bytes. |
| [Sparse systems](../crates/inla-core/src/sparse.rs) | Natural ordering skips adjacency construction. AMD and METIS use inverse permutations. Symbolic reach feeds panels up to width 32. Takahashi variances are restored to input order. A 100 × 100 grid checks the METIS determinant and inverse trace against the separable spectrum. A 10,000-node chain checks AMD against scalar LDL. |
| [Inference](../crates/inla-core/src/inference.rs) | Gaussian-only fits bypass Newton. Other likelihoods reuse Cholesky storage and solve buffers across Newton iterations. Constraints still require additional corrections. Conditional and cubic marginals, survival censoring, log variance derivatives, quadrature mass and mixture moments have analytic checks. |
| [Priors](../crates/inla-core/src/models.rs) | Tests cover disconnected BYM2 components and islands, triangle reversal, intrinsic RW2, constrained spatial and temporal products separately, PC log Jacobians and correlation tail calibration. |
| [Projection](../crates/inla-core/src/project.rs) | Barycentric interpolation, posterior covariance, normalized evidence and WAIC are checked on a three-vertex system. A repeated observation checks conditional predictive ordinates by deleting a row and refitting. |
| [Panel](../crates/inla-core/src/panel.rs) | Tiled AR(1) forward elimination and backward smoothing compute means and diagonal variances. Tests compare negative correlation, missing observations and different tile widths against general sparse inference. The full public workload exercises scoped threads. |
| [Regression](../crates/inla-core/src/regression.rs) | Thin SVD removes alias directions. Tests cover duplicate columns, unit leverage, rank loss on deletion, clustered corrections, HAC and reproducible wild bootstrap. |
| [CLI](../crates/inla-cli/src/main.rs) | [Dense checks](../benchmarks/check.py) compare every mode, corrected mean and variance on a mixed 12 × 12 grid under all three orderings. [File checks](../benchmarks/diagnostics.py) use statsmodels for classical, HC, HAC and CRV1, NumPy for duplicate columns, CRV2 and explicit cluster jackknife, and SciPy band solves for Banks volatility at fixed precision. |
| [Benchmarks](../crates/inla-cli/src/bin/kernel.rs) | The old deterministic synthetic diagonal timed variances alone. The replacement uses all 330,652 daily returns and compares two complete arrays and both sums to SciPy, [Clang](../benchmarks/reference.c) and [base R](../benchmarks/reference.R). The [report generator](../benchmarks/report.py) reads the saved JSON without remeasuring. |

## Interpretation and remaining boundaries

The [original tests](../crates/inla-core/tests/invariants.rs) and [extended tests](../crates/inla-core/tests/extended.rs) cover mathematical identities and rejection paths. The benchmark measures a specialized smoother with fixed hyperparameters. Its timings exclude sparse ordering, ingestion, general meshes and hyperparameter integration. The integrated Banks example checks weight normalization, edge density and finite moments. Only its fixed-precision conditional fit has an independent numerical oracle. No direct comparison to R-INLA was run.

Constrained systems store dense correction vectors. Projected Gaussian diagnostics require one solve per observation. The fixed-effect diagnostic is a separate dense regression and does not adjust Bayesian uncertainty. The CLI preserves row order and leaves calendar spacing to the analyst.
