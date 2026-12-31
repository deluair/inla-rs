"""Independent untimed checks of the file interface and nonlinear inference."""

import io
import json
import subprocess
from pathlib import Path

import numpy as np
import statsmodels
import statsmodels.api as sm
from scipy.linalg import solve_banded, solveh_banded
from scipy.linalg.lapack import dpttrf

CLI = "target/release/inla-cli"


def run(*args):
    return subprocess.run([CLI, *args], capture_output=True, text=True, check=True)


def regression(path, names, y, dates):
    response = y[names.index("Banks")] / 100
    x = sm.add_constant(y[[names.index("Oil"), names.index("Food")]].T / 100)
    model = sm.OLS(response, x).fit()
    checks = {}
    for method, options, kwargs in [
        ("classical", [], {}),
        *[(f"hc{i}", [], {}) for i in range(4)],
        ("hac", ["5"], {"maxlags": 5, "use_correction": False}),
        ("crv1", ["date"], {"groups": dates}),
    ]:
        rust = json.loads(
            run("regress", path, "Banks", "Oil,Food", method, *options).stdout
        )
        if method == "classical":
            ref = model
        else:
            kind = "cluster" if method == "crv1" else method.upper()
            ref = model.get_robustcov_results(cov_type=kind, **kwargs)
        err = max(
            np.max(abs(ref.params - rust["coefficients"])),
            np.max(abs(ref.bse - rust["se"])),
        )
        assert err <= 1e-10, (method, err)
        checks[method] = float(err)
    alias = json.loads(run("regress", path, "Banks", "Oil,Food,Oil", "hc3").stdout)
    beta = np.linalg.lstsq(x[:, [0, 1, 2, 1]], response, rcond=None)[0]
    checks["alias"] = float(np.max(abs(beta - alias["coefficients"])))
    assert alias["rank"] == 3 and checks["alias"] <= 1e-10, alias
    # Exercise JSON nulls and cluster deletion against explicit refits.
    groups = dates[:120] // 100
    out = Path("target/cluster.json")
    out.write_text(
        json.dumps(
            [
                {"y": float(r), "a": float(a), "b": float(b), "g": int(g)}
                for r, (_, a, b), g in zip(response, x, groups)
            ]
            + [{"y": None}]
        )
    )
    sample = x[: len(groups)]
    ids = np.unique(groups)
    for kind in ("crv2", "crv3"):
        rust = json.loads(run("regress", out, "y", "a,b", kind, "g").stdout)
        assert rust["dropped"] == 1
        yy = response[: len(groups)]
        pinv = np.linalg.pinv(sample)
        resid = yy - sample @ (pinv @ yy)
        scores = []
        for g in ids:
            idx = groups == g
            if kind == "crv3":
                scores.append(np.linalg.lstsq(sample[~idx], yy[~idx], rcond=None)[0])
            else:
                h = sample[idx] @ pinv[:, idx]
                s, u = np.linalg.eigh(np.eye(len(h)) - h)
                scores.append(pinv[:, idx] @ u @ ((u.T @ resid[idx]) / np.sqrt(s)))
        scores = np.array(scores)
        if kind == "crv3":
            scores -= scores.mean(axis=0)
            scores *= np.sqrt((len(ids) - 1) / len(ids))
        checks[kind] = float(np.max(abs(np.linalg.norm(scores, axis=0) - rust["se"])))
        assert checks[kind] <= 1e-10
    return {"statsmodels": statsmodels.__version__, "max_abs_errors": checks}


def volatility(path, y, dates):
    # Independent Newton system with LAPACK band solves for fixed tau=1.
    rho = 0.98
    a = 1 / (1 - rho**2)
    q = np.full_like(y, a * (1 + rho**2))
    q[[0, -1]] = a
    off = np.full(len(y) - 1, -a * rho)
    band = np.zeros((2, len(y)))
    band[1, :-1] = off
    x = np.zeros_like(y)
    for _ in range(30):
        h = 0.5 * y * y * np.exp(-x)
        band[0] = q + h
        mode = solveh_banded(band, h * (1 + x) - 0.5, lower=True)
        if np.max(abs(x - mode)) < 1e-13:
            break
        x = mode
    else:
        raise ValueError("SV oracle did not converge")
    d, e, info = dpttrf(band[0], off)
    assert info == 0
    upper = np.ones_like(band)
    upper[0, 1:] = -e * e
    var = solve_banded((0, 1), upper, 1 / d)
    mean = mode + solveh_banded(band, 0.5 * h * var, lower=True)
    fit = run("series", path, "Banks", "sv", ".98", "1", ".01")
    actual = np.loadtxt(io.StringIO(fit.stdout), delimiter=",", skiprows=1)
    errors = abs(actual[:, 1:] - np.column_stack([mean, var])).max(axis=0)
    assert errors.max() <= 1e-10, errors
    pc = run("series", path, "Banks", "sv", ".98", "pc", ".01")
    grid = json.loads(pc.stderr)
    assert abs(sum(grid["weights"]) - 1) < 1e-10 and grid["endpoint_ratio"] < 1e-5
    integrated = np.loadtxt(io.StringIO(pc.stdout), delimiter=",", skiprows=1)
    assert np.isfinite(integrated).all() and np.all(integrated[:, 2] > 0)
    peak = np.argmax(integrated[:, 1])
    return {
        "fixed_tau_max_abs_errors": errors.tolist(),
        "grid_nodes": len(grid["theta"]),
        "posterior_mean_tau": float(np.dot(np.exp(grid["theta"]), grid["weights"])),
        "endpoint_ratio": grid["endpoint_ratio"],
        "peak_date": int(dates[peak]),
        "peak_mean_log_variance": float(integrated[peak, 1]),
        "peak_geometric_sd_pct": float(np.exp(0.5 * integrated[peak, 1])),
    }
