"""Visualize the Ref / Fast / Super matrix multiplication benchmark."""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, NullLocator


COLORS = {"Ref": "#64748b", "Fast": "#2563eb", "Super": "#0d9488"}
BG = "#f1f5f9"
INK = "#172b4d"
MUTED = "#64748b"


def number(token: str) -> float:
    """Accept common placeholders for skipped reference measurements."""
    token = token.strip().replace(",", ".").rstrip("xX×")
    if token.lower() in {"-", "--", "---", "—", "–", "n/a", "na", "nan", "skip", "skipped"}:
        return np.nan
    try:
        value = float(token)
    except ValueError as exc:
        raise ValueError(f"Invalid numeric field: {token!r}") from exc
    return value if np.isfinite(value) else np.nan


def load_benchmark(path: Path) -> np.ndarray:
    rows = []
    # The existing C table has 12 columns, separated by whitespace.
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
        if not re.match(r"^\s*\d+\s+\d+\s+", line):
            continue
        fields = line.split()
        if len(fields) != 12:
            raise ValueError(f"Line {line_no}: expected 12 columns, got {len(fields)}: {line}")
        try:
            rows.append([number(field) for field in fields])
        except ValueError as exc:
            raise ValueError(f"Line {line_no}: {exc}") from exc
    if not rows:
        raise ValueError("No benchmark rows found. Expected the original 12-column C table.")
    data = np.asarray(rows, dtype=float)
    data = data[np.argsort(data[:, 0])]
    if np.any(~np.isfinite(data[:, :2])) or np.any(data[:, :2] <= 0):
        raise ValueError("N and Runs must be positive finite values.")
    if len(np.unique(data[:, 0])) != len(data):
        raise ValueError("Duplicate matrix sizes found.")
    if np.any(~np.isfinite(data[:, [3, 5]])) or np.any(data[:, [3, 5]] <= 0):
        raise ValueError("Fast and Super execution times must be positive finite values.")
    return data


def ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.full(numerator.shape, np.nan, dtype=float)
    valid = np.isfinite(numerator) & np.isfinite(denominator) & (numerator > 0) & (denominator > 0)
    np.divide(numerator, denominator, out=result, where=valid)
    return result


def annotate(ax, x, y, label, color, offset=(7, 9)):
    ax.annotate(label, (x, y), xytext=offset, textcoords="offset points",
                fontsize=9, fontweight="bold", color=color,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "none", "alpha": .9})


def style_axis(ax, title, ylabel, n, x):
    ax.set_title(title, loc="left", pad=15, fontsize=14, fontweight="bold", color=INK)
    ax.set_ylabel(ylabel, color=MUTED, labelpad=8)
    ax.set_xlabel("Matrix size N (N × N)", color=MUTED, labelpad=7)
    ax.set_xticks(x, [str(int(value)) for value in n], rotation=35, ha="right")
    ax.set_xlim(-.35, len(x) - .55 if len(x) > 1 else .65)
    ax.grid(axis="y", color="#e2e8f0", linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, colors=MUTED, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_facecolor("white")


def line(ax, x, values, label, marker="o", **kwargs):
    ax.plot(x, values, label=label, color=COLORS[label], marker=marker,
            markersize=5.5, linewidth=2.3, markeredgecolor="white", markeredgewidth=.8, **kwargs)


def legend(ax):
    ax.legend(loc="best", frameon=False, fontsize=10, labelcolor=INK)


def build_figure(data: np.ndarray):
    n, runs, ref, fast, fast_std, super_, super_std, _, _, _, _, _ = data.T
    ref = np.where(np.isfinite(ref) & (ref > 0), ref, np.nan)
    fast_ref = ratio(ref, fast)
    super_ref = ratio(ref, super_)
    super_fast = ratio(fast, super_)
    # Conventional GEMM operation count (2*N**3), time in milliseconds.
    fast_gflops = 2 * n**3 / (fast * 1e6)
    super_gflops = 2 * n**3 / (super_ * 1e6)
    x = np.arange(len(n))

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "figure.facecolor": BG, "axes.facecolor": "white",
        "savefig.facecolor": BG, "text.color": INK,
    })
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), layout="constrained")
    fig.suptitle("Matrix multiplication  /  Performance benchmark", fontsize=21,
                 fontweight="bold", color=INK)
    try:
        fig.canvas.manager.set_window_title("Matrix multiplication | Benchmark dashboard")
    except AttributeError:
        pass

    ax = axes[0, 0]
    style_axis(ax, "01  Execution time", "Time, ms (log scale)", n, x)
    ax.set_yscale("log")
    ax.yaxis.set_minor_locator(NullLocator())
    line(ax, x, ref, "Ref", linestyle="--")
    line(ax, x, fast, "Fast")
    line(ax, x, super_, "Super", marker="s")
    for values, std, label in ((fast, fast_std, "Fast"), (super_, super_std, "Super")):
        valid = np.isfinite(std) & (std >= 0) & (values - std > 0)
        ax.errorbar(x[valid], values[valid], yerr=std[valid], fmt="none",
                    ecolor=COLORS[label], alpha=.55, capsize=3, linewidth=1)
    legend(ax)

    ax = axes[0, 1]
    style_axis(ax, "02  Computational throughput", "GFLOPS", n, x)
    line(ax, x, fast_gflops, "Fast")
    line(ax, x, super_gflops, "Super", marker="s")
    ax.set_ylim(bottom=0, top=max(np.max(fast_gflops), np.max(super_gflops))*1.18)
    for values, label, offset in ((fast_gflops, "Fast", (0, 9)), (super_gflops, "Super", (0, -17))):
        idx = int(np.argmax(values))
        annotate(ax, x[idx], values[idx], f"{values[idx]:.1f}", COLORS[label], offset)
    legend(ax)

    ax = axes[1, 0]
    style_axis(ax, "03  Speedup vs. reference", "Speedup, ×", n, x)
    width = .34
    ax.bar(x - width/2, fast_ref, width=width, color=COLORS["Fast"], label="Fast", alpha=.93)
    ax.bar(x + width/2, super_ref, width=width, color=COLORS["Super"], label="Super", alpha=.93)
    ax.axhline(1, color=MUTED, linestyle="--", linewidth=1)
    ax.set_ylim(bottom=0)
    valid = np.isfinite(ref)
    if valid.any():
        idx = int(np.nanargmax(super_ref))
        annotate(ax, x[idx] + width/2, super_ref[idx], f"{super_ref[idx]:.1f}×", COLORS["Super"], (0, 6))
        ax.set_ylim(top=max(np.nanmax(fast_ref), np.nanmax(super_ref), 1)*1.23)
    else:
        ax.text(.5, .5, "Reference measurements unavailable", transform=ax.transAxes,
                ha="center", va="center", color=MUTED)
    if (~valid).any():
        ax.text(.98, .96, "Blank = Ref not measured", transform=ax.transAxes,
                ha="right", va="top", color=MUTED, fontsize=9)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    legend(ax)

    ax = axes[1, 1]
    style_axis(ax, "04  Effect of cache blocking", "Fast time / Super time, ×", n, x)
    ax.axhline(1, color=MUTED, linewidth=1.2, linestyle="--", label="Equal performance")
    ax.fill_between(x, 1, super_fast, where=super_fast >= 1, interpolate=True,
                    color=COLORS["Super"], alpha=.15)
    ax.fill_between(x, 1, super_fast, where=super_fast < 1, interpolate=True,
                    color="#dc2626", alpha=.12)
    line(ax, x, super_fast, "Super", marker="s")
    idx = int(np.nanargmax(super_fast))
    annotate(ax, x[idx], super_fast[idx], f"{super_fast[idx]:.2f}×", COLORS["Super"], (-37, 10))
    ax.set_ylim(bottom=min(.8, float(np.nanmin(super_fast))*.88),
                top=max(1.2, float(np.nanmax(super_fast))*1.22))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    legend(ax)
    return fig


def print_summary(data):
    n, _, ref, fast, _, super_, _, _, _, _, _, _ = data.T
    speedup = ratio(fast, super_)
    fast_gflops = 2*n**3/(fast*1e6)
    super_gflops = 2*n**3/(super_*1e6)
    print("\n=== Benchmark summary ===")
    for label, values in (("Fast", fast_gflops), ("Super", super_gflops)):
        i = int(np.argmax(values))
        print(f"Peak {label:5s}: {values[i]:.2f} GFLOPS (N={int(n[i])})")
    i = int(np.argmax(speedup))
    print(f"Best cache-blocking speedup: {speedup[i]:.2f}x (N={int(n[i])})")
    print(f"Largest matrix N={int(n[-1])}: {speedup[-1]:.2f}x speedup, "
          f"{100*(1-super_[-1]/fast[-1]):.1f}% less time")
    for label, values in (("Fast", fast), ("Super", super_)):
        r = ratio(ref, values)
        if np.isfinite(r).any():
            i = int(np.nanargmax(r))
            print(f"Best {label} vs Ref: {r[i]:.2f}x (N={int(n[i])})")
    print("\nGFLOPS = 2*N^3 / time_seconds / 1e9; error bars = reported standard deviation.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=Path("benchmark.txt"))
    parser.add_argument("--save", type=Path, help="Also save the dashboard to a PNG, SVG, or PDF file.")
    args = parser.parse_args()
    try:
        data = load_benchmark(args.input)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print_summary(data)
    fig = build_figure(data)
    if args.save:
        fig.savefig(args.save, dpi=220, bbox_inches="tight")
        print(f"Saved figure to {args.save}")
    plt.show()


if __name__ == "__main__":
    main()
