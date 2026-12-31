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
    entries = [f"{i} {j} {q[i, j]}" for i, j in zip(*np.nonzero(np.tril(q)))]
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
    errors = {}
    for order in ("natural", "amd", "metis"):
        rows = output("target/release/inla-cli", order, input=data).splitlines()
        assert rows[0] == "mode,mean,variance"
        actual = np.loadtxt(rows[1:], delimiter=",")
        errors[order] = np.max(abs(actual - expected))
        assert errors[order] <= 1e-10
    return errors


def native(*cmd):
    samples = list(map(int, output(*cmd).splitlines()))
    assert len(samples) == 9 and min(samples) > 0
    return samples


def python_kernel(diag, rhs, k):
    from scipy.linalg.lapack import dpttrs

    # Zero links between industries allow one LAPACK call for the entire panel.
    n = diag.size
    sub = np.full(n - 1, -k)
    sub[diag.shape[1] - 1 :: diag.shape[1]] = 0
    band = np.ones((2, n))
    times = []
    for run in range(12):
        d, e, b = diag.flatten(), sub.copy(), rhs.reshape(-1, 1).copy()
        start = time.perf_counter_ns()
        d, e, info = dpttrf(d, e, overwrite_d=True, overwrite_e=True)
        m, status = dpttrs(d, e, b, overwrite_b=True)
        np.square(e, out=band[0, 1:])
        np.negative(band[0, 1:], out=band[0, 1:])
        v = solve_banded((0, 1), band, 1 / d, check_finite=False, overwrite_b=True)
        elapsed = time.perf_counter_ns() - start
        assert info == status == 0
        if run >= 3:
            times.append(elapsed)
    np.concatenate([m.ravel(), v]).astype("<f8").tofile("target/scipy.bin")
    return times


def measured(mixed):
    import gzip
    import hashlib
    import os
    import shutil
    import struct

    path = Path("data/ff49_daily_2000_2026.csv.gz")
    raw = gzip.decompress(path.read_bytes())
    hashes = {
        name: hashlib.sha256(data).hexdigest()
        for name, data in [(path.name, path.read_bytes()), (path.stem, raw)]
    }
    assert all(h in Path("data/MANIFEST.md").read_text() for h in hashes.values())
    names = raw.splitlines()[0].decode().split(",")[1:]
    values = np.loadtxt(path, delimiter=",", skiprows=1)
    dates = values[:, 0].astype(int)
    y = np.ascontiguousarray(100 * values[:, 1:].T)
    assert y.shape == (49, 6748) and np.isfinite(y).all() and np.all(np.diff(dates) > 0)
    rho, tau = 0.95, 25.0
    w = np.ones_like(y)
    w[:, 1:] = 1 / (1 + y[:, :-1] ** 2)
    a = tau / (1 - rho * rho)
    prior = np.full(y.shape[1], a * (1 + rho * rho))
    prior[[0, -1]] = a
    d, b, k = w + prior, w * y, rho * a
    with open("target/inputs.bin", "wb") as f:
        f.write(struct.pack("<QQd", len(dates), len(names), k))
        d.astype("<f8").tofile(f)
        b.astype("<f8").tofile(f)

    runs = {
        "rust": native("target/release/kernel"),
        "clang": native("target/reference"),
        "scipy": python_kernel(d, b, k),
    }
    versions = {
        "rust": output("rustc", "-V"),
        "clang": output("clang", "--version").splitlines()[0],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    if shutil.which("Rscript"):
        runs["r"] = native("Rscript", "--vanilla", "benchmarks/reference.R")
        versions["r"] = output("Rscript", "--vanilla", "-e", "cat(R.version.string)")
    arrays = {
        name: np.fromfile(f"target/{name}.bin", dtype="<f8").reshape(2, *y.shape)
        for name in runs
    }
    results = {}
    for name, times in runs.items():
        arr = arrays[name]
        diff = np.abs(arr - arrays["rust"]).max(axis=(1, 2))
        sums = arr.sum(axis=(1, 2))
        errors = abs(sums - arrays["rust"].sum(axis=(1, 2)))
        assert np.max([diff, errors]) <= 1e-10, (name, diff, errors)
        results[name] = {
            "samples_ns": times,
            "median_ms": statistics.median(times) / 1e6,
            "speedup": statistics.median(times) / statistics.median(runs["rust"]),
            "checksums": sums.tolist(),
            "checksum_errors": errors.tolist(),
            "max_abs_errors": diff.tolist(),
        }
    m, v = arrays["rust"]
    examples = []
    for name in ["Banks", "Oil", "Softw", "Food"]:
        i = names.index(name)
        j = y[i].argmin()
        examples.append(
            {
                "industry": name,
                "date": int(dates[j]),
                "return_pct": y[i, j],
                "mean_pct": m[i, j],
                "sd_pct": np.sqrt(v[i, j]),
                "avg_pct": y[i].mean(),
            }
        )
    from diagnostics import regression, volatility

    fixed = regression(path, names, y, dates)
    sv = volatility(path, y[names.index("Banks")], dates)
    result = {
        "mixed_likelihood_max_abs_errors": mixed,
        "regression": fixed,
        "banks_sv": sv,
        "utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "host": platform.platform(),
        "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "versions": versions,
        "rustflags": os.environ.get("RUSTFLAGS"),
        "clangflags": os.environ["CLANGFLAGS"],
        "sha256": hashes,
        "series": len(names),
        "dates": len(dates),
        "observations": y.size,
        "warmups": 3,
        "native_workers": 4,
        "kernel": "AR1 posterior solve and selected inverse",
        "rho": rho,
        "precision": tau,
        "output_order": ["posterior mean", "posterior variance"],
        "engines": results,
        "empirical": examples,
    }
    if platform.system() == "Darwin":
        result["cpu"] = output("sysctl", "-n", "machdep.cpu.brand_string")
        result["memory_bytes"] = int(output("sysctl", "-n", "hw.memsize"))
    Path("benchmarks/results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        {
            k: (v["median_ms"], v["speedup"], v["max_abs_errors"])
            for k, v in results.items()
        }
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    measured(parity())
