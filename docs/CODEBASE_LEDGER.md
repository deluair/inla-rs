# Codebase ledger

## VERIFIED 2026-12-30 (America/New_York)

Local release verification via `scripts/verify.sh` exited 0. The [benchmark receipt](../benchmarks/results.json) uses UTC. Seven [Rust integration tests](../crates/inla-core/tests/invariants.rs) passed.

| Module | Invariant and verification |
|---|---|
| [Sparse](../crates/inla-core/src/sparse.rs) | One symmetric triangle, inverse permutation into factor order, results restored to input order. METIS 100 × 100 grid log determinant and inverse trace agree with the separable spectrum. AMD 10,000-node AR(1) variances agree with tridiagonal LDL. |
| [Models](../crates/inla-core/src/models.rs) | BYM2 two-component covariance, island variance and constrained determinant checked analytically. FEM constant and contrast vectors checked under triangle reversal. RW2 Kronecker covariance, constrained determinant and PC Jacobians checked. |
| [Inference](../crates/inla-core/src/inference.rs) | Gaussian evidence, mixture variance, conditional log ratios and Poisson cubic expansion checked. Constraints use orthonormal directions, temporary diagonal pins and rank-one covariance corrections. |
| [CLI](../crates/inla-cli/src/main.rs) | [Python parity](../benchmarks/check.py) compares mode, corrected mean and variance on a 12 × 12 mixed-likelihood grid against dense NumPy solves for all three orderings. |
| [Rust benchmark](../crates/inla-cli/src/bin/kernel.rs) | [Clang reference](../benchmarks/reference.c) and SciPy agree exactly on the ordered variance checksum across nine measured runs each. Three warmups excluded. |

## Limits recorded 2026-12-30

The benchmark covers tridiagonal LDL and selected inversion only. No performance claim for general meshes or validation against R-INLA. Intrinsic temporal constraints scale with spatial dimension. Evidence comparisons require unchanged likelihood constants. No hosted workflows.
