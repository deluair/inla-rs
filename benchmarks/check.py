"""Run from repository root after release compilation."""
import datetime
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import solve_banded
from scipy.linalg.lapack import dpttrf
from scipy.special import expit


def output(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def parity():
    side = 12
    n = side**2
    path = np.diag(np.ones(side - 1), 1)
    adjacency = np.kron(np.eye(side), path) + np.kron(path, np.eye(side))
    q = 5 * np.eye(n) - adjacency - adjacency.T
    entries = [f"{i} {j} {q[i,j]}" for i, j in zip(*np.nonzero(np.tril(q)))]
    obs = ["p 2 1", "g 1 3", "b 4 5", "-"] * (n // 4)
    data = "\n".join([f"{n} {len(entries)}", *entries, *obs])
    x = np.zeros(n)
    for _ in range(12):
        p = expit(x[2::4])
        mu = np.exp(x[::4])
        g = (-q @ x).reshape(-1, 4)
        g[:, 0] += 2 - mu
        g[:, 1] += 3 * (1 - x[1::4])
        g[:, 2] += 4 - 5 * p
        h = np.zeros_like(g)
        h[:, 0], h[:, 1], h[:, 2] = mu, 3, 5 * p * (1 - p)
        a = q + np.diag(h.ravel())
        x += np.linalg.solve(a, g.ravel())
    cov = np.linalg.inv(a)
    v = np.diag(cov)
    third = np.zeros_like(x)
    third[::4], third[2::4] = -mu, h[:, 2] * (2 * p - 1)
    expected = np.column_stack((x, x + 0.5 * cov @ (third * v), v))
    for order in ("natural", "amd", "metis"):
        rows = output("target/release/inla-cli", order, input=data).splitlines()
        assert rows[0] == "mode,mean,variance"
        actual = np.loadtxt(rows[1:], delimiter=",")
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-11)


def native(binary):
    rows = [line.split() for line in output(binary).splitlines()]
    assert len(rows) == 9
    return [int(t) for t, _ in rows], [float(s) for _, s in rows]


def python_kernel():
    n = 100_000
    diag = 2.125 + (np.arange(n) % 17) / 64
    sub = -np.ones(n - 1)
    band = np.zeros((2, n))
    times, sums = [], []
    for run in range(12):
        d, e = diag.copy(), sub.copy()
        start = time.perf_counter_ns()
        d, e, info = dpttrf(d, e, overwrite_d=True, overwrite_e=True)
        assert info == 0
        band[0, 1:] = -(e * e)
        band[1] = 1
        v = solve_banded((0, 1), band, 1 / d, check_finite=False, overwrite_b=True)
        elapsed = time.perf_counter_ns() - start
        if run >= 3:
            times.append(elapsed)
            sums.append(np.cumsum(v)[-1].item())
    return times, sums


parity()
runs = {"rust": native("target/release/kernel"), "clang": native("target/reference"),
        "scipy": python_kernel()}
checks = {key: values[0] for key, (_, values) in runs.items()}
assert len({v for _, values in runs.values() for v in values}) == 1, checks
medians = {key: statistics.median(times) for key, (times, _) in runs.items()}
result = {
    "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "host": platform.platform(), "cpu": platform.processor(),
    "rust": output("rustc", "-V"), "clang": output("clang", "--version").splitlines()[0],
    "flags": "-O3 -ffp-contract=off", "python": platform.python_version(),
    "numpy": np.__version__, "scipy": scipy.__version__,
    "kernel": "tridiagonal LDL and selected inverse", "n": 100000,
    "warmup": 3, "samples_ns": {k: t for k, (t, _) in runs.items()},
    "median_ns": medians, "checksum": checks,
    "speedup": {k: t / medians["rust"] for k, t in medians.items() if k != "rust"},
}
if platform.system() == "Darwin":
    result["cpu"] = output("sysctl", "-n", "machdep.cpu.brand_string")
Path("benchmarks/results.json").write_text(json.dumps(result, indent=2) + "\n")
print(medians, checks, result["speedup"])
