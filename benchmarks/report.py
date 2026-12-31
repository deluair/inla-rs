"""Refresh only the measured sections of README.md from the local receipt."""

import json
from pathlib import Path


def date(day):
    s = str(day)
    return f"{s[:4]}-{s[4:6]}-{s[6:]}"


def empirical(data):
    yield "| Industry | Average return | Worst date | Return | Smoothed mean | Posterior SD |"
    yield "|---|---:|---|---:|---:|---:|"
    for row in data["empirical"]:
        yield (
            f"| {row['industry']} | {row['avg_pct']:.4f} | {date(row['date'])} |"
            f" {row['return_pct']:.2f} | {row['mean_pct']:.4f} | {row['sd_pct']:.4f} |"
        )
    sv = data["banks_sv"]
    yield ""
    yield (
        f"The Banks volatility fit peaked on **{date(sv['peak_date'])}**. "
        f"The posterior geometric mean of daily conditional SD reached "
        f"**{sv['peak_geometric_sd_pct']:.3f}%**. The {sv['grid_nodes']}-node "
        f"grid gave posterior mean precision {sv['posterior_mean_tau']:.5f}."
    )


def timings(data):
    names = {
        "rust": "Rust",
        "clang": "Clang C",
        "scipy": "Python / SciPy",
        "r": "Base R",
    }
    yield (
        f"Measured on {data['cpu']} ({data['logical_cpus']} logical CPUs) "
        f"on {data['utc'][:10]} UTC."
    )
    yield ""
    yield "| Engine | Median ms | Time / Rust | Max mean error | Max variance error | Mean sum error | Variance sum error |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for engine, result in data["engines"].items():
        errors = result["max_abs_errors"] + result["checksum_errors"]
        yield (
            f"| {names[engine]} | {result['median_ms']:.6f} | {result['speedup']:.3f}× | "
            + " | ".join(f"{e:.6g}" for e in errors)
            + " |"
        )
    m, v = data["engines"]["rust"]["checksums"]
    yield ""
    yield f"Rust mean sum `{m}`, variance sum `{v}`. All errors are absolute differences from Rust."


if __name__ == "__main__":
    receipt = json.loads(Path("benchmarks/results.json").read_text())
    readme = Path("README.md")
    text = readme.read_text()
    for section in (empirical, timings):
        tag = f"<!-- {section.__name__} -->"
        before, _, after = text.split(tag)
        text = (
            before + tag + "\n\n" + "\n".join(section(receipt)) + "\n\n" + tag + after
        )
    readme.write_text(text)
