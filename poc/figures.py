"""Charts of this proof of concept, drawn from results/*.json. No measured number is typed here."""

from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, NullFormatter

from .icl.tables import FEATURE_NAMES
from .results import ResultReader

FigureBuilder = Callable[[ResultReader], Figure]

NAVY, ORANGE, TEAL, GOLD, GREY = "#0F3F7D", "#E8743B", "#1B9E8A", "#D9A400", "#8A94A0"
INK, MUTED, GRID, AXIS = "#191919", "#5F6B7A", "#E6E9ED", "#C2C8D0"
COLORS = {
    "TabICLv2": NAVY,
    "XGBoost (default)": ORANGE,
    "XGBoost (tuned)": GOLD,
    "LightGBM (default)": TEAL,
    "Linear model": GREY,
}
SHORT = {
    "TabICLv2": "TabICLv2",
    "XGBoost (default)": "XGBoost\ndefault",
    "XGBoost (tuned)": "XGBoost\ntuned",
    "LightGBM (default)": "LightGBM\ndefault",
    "Linear model": "Linear\nmodel",
}
TICK = {
    "TabICLv2": "TabICLv2",
    "XGBoost (default)": "XGB\ndefault",
    "XGBoost (tuned)": "XGB\ntuned",
    "LightGBM (default)": "LGBM\ndefault",
    "Linear model": "Linear",
}
INSTALLED = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update(
    {
        "font.family": [
            f for f in ("Inter", "Arial", "Helvetica Neue", "DejaVu Sans") if f in INSTALLED
        ],
        "font.size": 11,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "lines.linewidth": 2.2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
    }
)


def draw_all(
    results: ResultReader, folder: Path, figures: Mapping[str, FigureBuilder] | None = None
) -> Iterator[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    for name, draw in (FIGURES if figures is None else figures).items():
        figure = draw(results)
        path = folder / f"{name}.png"
        figure.savefig(path, dpi=170, facecolor="white")
        plt.close(figure)
        yield path


def _titled(fig: Figure, title: str, note: str, top: float = 0.84) -> Figure:
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.text(0.015, 0.975, title, fontsize=14.5, weight="bold", va="top", color=INK)
    fig.text(0.015, 0.905, note, fontsize=10.5, color=MUTED, va="top")
    return fig


def _plain_log_axis(ax: "plt.Axes", ticks: list[int]) -> None:
    ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())


def in_context_houses(results: ResultReader) -> Figure:
    h = results.load("01_qassmax")["houses"]
    weights = np.array(h["weights"])
    prices = np.array(h["prices"])
    features = np.array(h["features"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8), width_ratios=[1.25, 1])

    labels = [
        f"{a:g} m², {r:g} rooms, {g:g} yrs\nprice {p:g}"
        for (a, r, g), p in zip(features, prices, strict=True)
    ]
    order = np.arange(len(weights))
    colors = [NAVY if w >= 0.1 else "#B7C6DA" for w in weights]
    bars = left.barh(order, weights * 100, color=colors, height=0.62)
    left.bar_label(bars, [f"{w * 100:.1f}%" for w in weights], padding=4, color=INK)
    left.set_yticks(order, labels)
    left.invert_yaxis()
    left.set_xlim(0, max(weights) * 100 * 1.2)
    left.set_xlabel("Weight given to each sold house (%)")
    left.grid(axis="y", visible=False)
    new = h["new_house"]
    left.set_title(
        f"New house: {new[0]:g} m², {new[1]:g} rooms, {new[2]:g} years",
        loc="left",
        fontsize=11,
        color=INK,
    )

    names = ["Our small\npicture", "Real\nTabICLv2", "XGBoost\n(default)"]
    values = [h["prediction"], h["tabicl_prediction"], h["xgboost_prediction"]]
    bars = right.bar(names, values, color=["#B7C6DA", NAVY, ORANGE], width=0.58)
    right.bar_label(bars, [f"{v:.1f}" for v in values], padding=4, color=INK)
    low, high = float(min(prices[3:])), float(max(prices[3:]))
    right.axhspan(low, high, color="#EEF1F5", zorder=0)
    right.axhline(high, color=AXIS, lw=1, ls="--", zorder=1)
    right.text(
        -0.45,
        25.2,
        f"shaded band: prices of the three large houses ({low:g} to {high:g})",
        ha="left",
        va="center",
        fontsize=9.5,
        color=MUTED,
    )
    right.set_xlim(-0.55, 2.55)
    right.set_ylim(0, 26.5)
    right.set_ylabel("Predicted price")
    right.grid(axis="x", visible=False)
    right.set_title("Three predictions for the new house", loc="left", fontsize=11, color=INK)
    _ = FEATURE_NAMES
    return _titled(
        fig,
        "A new house is priced by looking back at similar sold houses",
        "Left: weights from our small from-scratch picture. "
        "Right: the prediction is a weighted blend of known prices",
    )


def attention_scaling(results: ResultReader) -> Figure:
    curve = results.load("01_qassmax")["curve"]
    n = [r["context_rows"] for r in curve]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, a, b, ylabel in (
        (
            left,
            "standard_weight_on_match",
            "scaled_weight_on_match",
            "Weight placed on the matching row",
        ),
        (
            right,
            "standard_entropy",
            "scaled_entropy",
            "How spread out the weights are (0 = focused, 1 = flat)",
        ),
    ):
        ax.plot(n, [r[a] for r in curve], "o-", color=ORANGE, ms=6, label="Standard softmax")
        ax.plot(
            n, [r[b] for r in curve], "o-", color=NAVY, ms=6, label="Scaled by log(n), as in SSMax"
        )
        _plain_log_axis(ax, n)
        ax.set_xlabel("Training rows the model can look at")
        ax.set_ylabel(ylabel)
        ax.set_ylim(-0.03, 1.05)
    left.legend(loc="center right", bbox_to_anchor=(1.0, 0.42))
    left.set_title("Does attention still find the right row?", loc="left", fontsize=11, color=INK)
    right.set_title("Or does it fade into an even blur?", loc="left", fontsize=11, color=INK)
    return _titled(
        fig,
        "Standard attention fades as the table grows; log(n) scaling keeps it sharp",
        "One matching training row hidden among random rows, averaged over 20 repeats",
    )


def cold_start(results: ResultReader) -> Figure:
    data = results.load("02_cold_start")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    panels = (
        ("california", "California house values", "Typical miss (RMSE, lower is better)"),
        ("adult", "Census income (adult)", "Log loss (lower is better)"),
    )
    for ax, (name, title, ylabel) in zip(axes, panels, strict=True):
        runs = data[name]["runs"]
        metric = data[name]["metric"]
        sizes = sorted({r["rows"] for r in runs})
        for model in ("TabICLv2", "XGBoost (tuned)", "XGBoost (default)", "Linear model"):
            means = [
                np.mean([r[metric] for r in runs if r["rows"] == n and r["model"] == model])
                for n in sizes
            ]
            style = "--" if model == "Linear model" else "-"
            ax.plot(sizes, means, style, marker="o", ms=6, color=COLORS[model], label=model)
        _plain_log_axis(ax, sizes)
        ax.set_xlabel("Training rows")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
    axes[0].legend(loc="upper right")
    return _titled(
        fig,
        "With few rows, TabICLv2 starts ahead without any tuning",
        f"Average over 3 random splits, each tested on "
        f"{data['adult']['test_rows']:,} held-out rows",
    )


def benchmark(results: ResultReader) -> Figure:
    data = results.load("03_benchmark")
    titles = {
        "breast_cancer": "Breast cancer",
        "wine": "Wine",
        "adult": "Adult income",
        "california": "California housing",
        "diabetes": "Diabetes",
    }
    fig, axes = plt.subplots(1, len(data), figsize=(14, 4.8))
    for ax, (name, table) in zip(axes, data.items(), strict=True):
        metric = table["metric"]
        models = list(COLORS)
        means = [np.mean([r[metric] for r in table["runs"] if r["model"] == m]) for m in models]
        bars = ax.bar(range(len(models)), means, color=[COLORS[m] for m in models], width=0.68)
        best = int(np.argmin(means))
        bars[best].set_edgecolor(INK)
        bars[best].set_linewidth(1.6)
        fmt = "{:.3f}" if max(means) < 1 else ("{:.2f}" if max(means) < 10 else "{:.1f}")
        ax.bar_label(bars, [fmt.format(v) for v in means], padding=3, fontsize=9, color=INK)
        ax.set_xticks(range(len(models)), [TICK[m] for m in models], fontsize=8.5)
        ax.set_ylim(0, max(means) * 1.22)
        unit = "RMSE" if metric == "rmse" else "log loss"
        ax.set_title(
            f"{titles[name]}\n{table['rows']:,} rows, {unit}", loc="left", fontsize=10.5, color=INK
        )
        ax.grid(axis="x", visible=False)
    return _titled(
        fig,
        "Five public tables: lower bars are better",
        "Average over 3 splits. The outlined bar is the best on that table. "
        "XGB = XGBoost, LGBM = LightGBM. "
        "TabICLv2 uses its default settings",
    )


def latency_scaling(results: ResultReader) -> Figure:
    data = results.load("04_scaling")
    runs = data["runs"]
    sizes = data["sizes"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.7))

    def series(model: str, key: str) -> list[float]:
        return [
            float(np.mean([r[key] for r in runs if r["rows"] == n and r["model"] == model]))
            for n in sizes
        ]

    for model in ("TabICLv2", "XGBoost (default)"):
        left.plot(
            sizes, series(model, "total_seconds"), "o-", ms=6, color=COLORS[model], label=model
        )
        right.plot(
            sizes, series(model, "peak_memory_mb"), "o-", ms=6, color=COLORS[model], label=model
        )
    for ax in (left, right):
        _plain_log_axis(ax, sizes)
        ax.set_xlabel("Training rows")
    left.set_yscale("log")
    left.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    left.yaxis.set_minor_formatter(NullFormatter())
    left.set_ylabel(f"Seconds to fit and predict {data['test_rows']:,} rows")
    left.legend(loc="upper left")
    left.set_title("Time", loc="left", fontsize=11, color=INK)
    right.set_ylabel("Peak memory of the process (MB)")
    right.set_ylim(0, max(series("TabICLv2", "peak_memory_mb")) * 1.25)
    right.set_title("Memory", loc="left", fontsize=11, color=INK)
    return _titled(
        fig,
        "XGBoost answers almost instantly; TabICLv2 does its work at prediction time",
        "Adult income table, Apple M5 Max, TabICLv2 on the Apple GPU. "
        "Average of 2 runs, each in a fresh process",
    )


def shift_extrapolation(results: ResultReader) -> Figure:
    data = results.load("05_shift")
    trend, geo = data["trend"], data["california_by_location"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.8), width_ratios=[1.3, 1])
    x = np.array(trend["x"])
    left.plot(x, trend["truth"], color=INK, lw=1.4, ls=":", label="True line, y = 3x")
    for model in ("Linear model", "XGBoost (default)", "TabICLv2"):
        left.plot(
            x,
            trend["predictions"][model],
            color=COLORS[model],
            label=model,
            lw=2.4 if model != "Linear model" else 2,
        )
    left.axvspan(10, 20, color="#F3F5F8", zorder=0)
    left.axvline(10, color=AXIS, lw=1)
    left.text(15, 5, "beyond the\ntraining range", ha="center", color=MUTED, fontsize=10)
    left.set_xlabel("x")
    left.set_ylabel("Prediction")
    left.legend(loc="upper left")
    left.set_title("A straight line that keeps going", loc="left", fontsize=11, color=INK)

    models = ["TabICLv2", "XGBoost (default)", "Linear model"]
    width = 0.36
    pos = np.arange(len(models))
    from matplotlib.patches import Patch

    for k, (setup, alpha, hatch) in enumerate(
        (("random_split", 0.35, ""), ("north_south_split", 1.0, ""))
    ):
        vals = [geo[setup][m] for m in models]
        bars = right.bar(
            pos + (k - 0.5) * width,
            vals,
            width=width,
            color=[COLORS[m] for m in models],
            alpha=alpha,
            hatch=hatch,
        )
        right.bar_label(bars, [f"{v:.2f}" for v in vals], padding=3, fontsize=9, color=INK)
    right.legend(
        handles=[
            Patch(facecolor=GREY, alpha=0.35, label="Random split"),
            Patch(facecolor=GREY, label="Train south, test north"),
        ],
        loc="upper left",
    )
    right.set_xticks(pos, [SHORT[m].replace("\n(default)", "") for m in models])
    right.set_ylabel("Typical miss (RMSE)")
    right.set_ylim(0, max(geo["north_south_split"].values()) * 1.3)
    right.grid(axis="x", visible=False)
    right.set_title("California: same region or new region?", loc="left", fontsize=11, color=INK)
    return _titled(
        fig,
        "When the test rows differ from the training rows, simple models can win",
        "Left: trained on x from 0 to 10. Right: California districts, "
        "random split versus training in the south and testing in the north",
    )


def robustness(results: ResultReader) -> Figure:
    data = results.load("06_robustness")
    runs = data["runs"]
    conditions = (
        ("as_recorded", "As\nrecorded"),
        ("extra_missing", "20% extra\nmissing"),
        ("rescaled", "Columns\nrescaled"),
        ("noise_columns", "20 useless\ncolumns"),
    )
    models = ("TabICLv2", "XGBoost (default)", "Linear model")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    width = 0.26
    pos = np.arange(len(conditions))
    for k, model in enumerate(models):
        vals = [
            float(
                np.mean(
                    [r["log_loss"] for r in runs if r["condition"] == c and r["model"] == model]
                )
            )
            for c, _ in conditions
        ]
        bars = ax.bar(pos + (k - 1) * width, vals, width=width, color=COLORS[model], label=model)
        ax.bar_label(bars, [f"{v:.3f}" for v in vals], padding=3, fontsize=9, color=INK)
    ax.set_xticks(pos, [label for _, label in conditions])
    ax.set_ylabel("Log loss (lower is better)")
    ax.set_ylim(0, 0.5)
    ax.legend(loc="upper left", ncols=3)
    ax.grid(axis="x", visible=False)
    return _titled(
        fig,
        "Messy tables: missing values, odd scales and useless columns",
        f"Adult income, {data['train_rows']:,} training rows, "
        f"average over {len({r['seed'] for r in runs})} splits",
    )


FIGURES: dict[str, FigureBuilder] = {
    "in_context_houses": in_context_houses,
    "attention_scaling": attention_scaling,
    "cold_start": cold_start,
    "benchmark": benchmark,
    "latency_scaling": latency_scaling,
    "shift_extrapolation": shift_extrapolation,
    "robustness": robustness,
}
