"""Render the four M1 figures from an offline m1_stats.py JSON result."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter


INK = "#1b2836"
MUTED = "#516477"
GRID = "#dbe3ec"
REFERENCE = "#8192a7"
EQUIVALENCE = "#e5f0e9"
COLORS = ("#0072b2", "#d55e00", "#00885f", "#a24584", "#977000", "#5265b3", "#6f5343", "#417e91")
MARKERS = ("o", "s", "^", "D", "P", "v", "X", "h", "<", ">", "p", "d")
METRICS = (("d_prime", "Discrimination (d′)"), ("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"))
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 12,
    "axes.labelcolor": INK, "axes.edgecolor": GRID, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.titlepad": 13, "figure.facecolor": "white", "savefig.facecolor": "white",
    "figure.titlesize": 14, "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False,
}


def _valid(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def _model_styles(result):
    order = result.get("configuration_ids", []) or sorted(result.get("primary", {}).get("models", {}))
    return {model: (COLORS[index % len(COLORS)], MARKERS[index % len(MARKERS)])
            for index, model in enumerate(order)}


def _legend(figure, styles, plotted, *, ncols=4):
    handles = [Line2D([], [], color=color, marker=marker, markersize=7, markeredgecolor="white",
                      linestyle="none", label=model) for model, (color, marker) in styles.items() if model in plotted]
    if handles:
        text_width = 0.6 + 0.075 * max(len(handle.get_label()) for handle in handles)
        available_columns = max(1, int(figure.get_figwidth() / text_width))
        figure.legend(handles=handles, loc="outside lower center", ncols=min(ncols, len(handles), available_columns),
                      frameon=False, columnspacing=1.6, handletextpad=0.38)


def _axes_grid(axes, axis="both"):
    axes.set_axisbelow(True)
    axes.grid(axis=axis, color=GRID, linewidth=0.8, alpha=0.78)
    axes.tick_params(length=3, width=0.8)


def _interval(summary):
    bounds = summary.get("interval")
    if isinstance(bounds, list) and len(bounds) == 2 and all(_valid(value) for value in bounds):
        return bounds
    return None


def _interval_note(result):
    return f"{100 * (1 - result.get('alpha', 0.05)):g}% claim-cluster intervals"


def _cross(axes, x, y, color, marker):
    """Draw true interval endpoints even when a percentile interval excludes its point estimate."""
    x_estimate, y_estimate = x.get("estimate"), y.get("estimate")
    if not (_valid(x_estimate) and _valid(y_estimate)):
        return False
    x_bounds, y_bounds = _interval(x), _interval(y)
    if x_bounds:
        axes.hlines(y_estimate, *x_bounds, color=color, linewidth=1.3, alpha=0.6, zorder=2)
    if y_bounds:
        axes.vlines(x_estimate, *y_bounds, color=color, linewidth=1.3, alpha=0.6, zorder=2)
    axes.scatter(x_estimate, y_estimate, color=color, marker=marker, s=62, edgecolors="white",
                 linewidths=0.75, zorder=3)
    return True


def sdt_figure(result, styles):
    models = result.get("primary", {}).get("models", {})
    figure, axes = plt.subplots(figsize=(7.5, 5.0), layout="constrained")
    plotted = set()
    for model, (color, marker) in styles.items():
        summary = models.get(model, {}).get("intervals", {})
        if _cross(axes, summary.get("d_prime", {}), summary.get("criterion", {}), color, marker):
            plotted.add(model)
    if not plotted:
        plt.close(figure)
        return None
    axes.axhline(0, color=REFERENCE, linewidth=1, linestyle="--", zorder=1)
    axes.set(xlabel="Discrimination (d′)", ylabel="Criterion (c)")
    axes.set_title("A  Evidence sufficiency in the paired test", loc="left", fontweight="bold")
    axes.set_title(_interval_note(result), loc="right", color=MUTED, fontsize=8.3)
    _axes_grid(axes)
    _legend(figure, styles, plotted)
    return figure


def _correlation_label(axes, summary):
    estimate = summary.get("estimate")
    if not _valid(estimate):
        return
    bounds = _interval(summary)
    text = f"Spearman ρ = {estimate:.2f}"
    if bounds:
        text += f"  [{bounds[0]:.2f}, {bounds[1]:.2f}]"
    axes.set_title(text, loc="left", color=MUTED, fontsize=9, pad=6)


def recall_figure(result, styles):
    primary = result.get("primary", {})
    models, h1 = primary.get("models", {}), primary.get("H1", {})
    figure, panels = plt.subplots(ncols=2, figsize=(10.4, 4.8), sharey=True, layout="constrained")
    plotted = set()
    for axes, metric, axis_label, correlation in (
        (panels[0], "criterion", "Criterion (c)", "rho_recall_criterion"),
        (panels[1], "d_prime", "Discrimination (d′)", "rho_recall_discrimination"),
    ):
        for model, (color, marker) in styles.items():
            summary = models.get(model, {}).get("intervals", {})
            if _cross(axes, summary.get(metric, {}), summary.get("natural_recall", {}), color, marker):
                plotted.add(model)
        axes.set(xlabel=axis_label, ylim=(-0.06, 1.06), yticks=[0, .2, .4, .6, .8, 1])
        axes.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        _axes_grid(axes)
        _correlation_label(axes, h1.get(correlation, {}))
    if not plotted:
        plt.close(figure)
        return None
    figure.suptitle("B  Natural evidence-insufficiency recall", x=0.02, ha="left", fontweight="bold")
    figure.text(.985, .986, _interval_note(result), ha="right", va="top", color=MUTED, fontsize=8.3)
    panels[0].set_ylabel("Natural NEI recall")
    _legend(figure, styles, plotted)
    return figure


def _forest_panel(axes, contrast, styles, order, metric, margin):
    if margin is not None:
        axes.axvspan(-margin, margin, color=EQUIVALENCE, zorder=0)
        for edge in (-margin, margin):
            axes.axvline(edge, color="#6c8c78", linewidth=0.9, linestyle=":", zorder=1)
    axes.axvline(0, color=REFERENCE, linewidth=1, linestyle="--", zorder=1)
    for index, model in enumerate(order):
        effect = contrast.get("models", {}).get(model, {}).get(metric, {}).get("effect", {})
        estimate = effect.get("estimate")
        if not _valid(estimate):
            continue
        color, marker = styles[model]
        bounds = _interval(effect)
        if bounds:
            axes.hlines(index, *bounds, color=color, linewidth=1.6, alpha=.73, zorder=2)
        axes.scatter(estimate, index, marker=marker, s=53, color=color, edgecolors="white",
                     linewidths=.65, zorder=3)
    axes.set(yticks=list(range(len(order))), yticklabels=order, ylim=(len(order) - 0.45, -0.55))
    axes.spines["left"].set_visible(False)
    axes.tick_params(axis="y", length=0, pad=6)
    axes.xaxis.set_major_locator(MaxNLocator(nbins=6))
    _axes_grid(axes, axis="x")


def prompt_figure(result, styles, *, include_base_contrasts=False):
    h3 = result.get("H3", {})
    contrasts = []
    specifications = [
        ("strict_minus_loose", "Strict − loose", False),
        ("paraphrase_a_minus_b", "Paraphrase A − B", True),
    ]
    if include_base_contrasts:
        specifications.extend((
            ("paraphrase_a_minus_base", "Paraphrase A − base", True),
            ("paraphrase_b_minus_base", "Paraphrase B − base", True),
        ))
    for key, label, equivalence in specifications:
        contrast = h3.get(key, {})
        order = [model for model in styles if any(
            _valid(contrast.get("models", {}).get(model, {}).get(metric, {}).get("effect", {}).get("estimate"))
            for metric in ("criterion", "d_prime")
        )]
        if order:
            contrasts.append((contrast, label, order, equivalence))
    if not contrasts:
        return None
    margin = result.get("equivalence_margin")
    margin = margin if _valid(margin) and margin > 0 else None
    total_models = sum(len(order) for _, _, order, _ in contrasts)
    figure, panels = plt.subplots(nrows=len(contrasts), ncols=2, sharey="row", squeeze=False,
                                 figsize=(9.7, max(4.1, 1.8 + total_models * 0.28)), layout="constrained")
    intervals = _interval_note(result)
    note = intervals if margin is None else f"{intervals} · Shading marks the equivalence range ±{margin:g}"
    figure.suptitle("C  Changes under evidence-policy wording", x=0.02, ha="left", fontweight="bold", fontsize=13)
    figure.text(.985, .986, note, ha="right", va="top", color=MUTED, fontsize=8.3)
    for index, (contrast, label, order, equivalence) in enumerate(contrasts):
        for column, metric, title, shade in (
            (0, "criterion", "Criterion", margin if equivalence else None),
            (1, "d_prime", "Discrimination", margin),
        ):
            axes = panels[index, column]
            _forest_panel(axes, contrast, styles, order, metric, shade)
            axes.set_title(f"{label} · {title}", loc="left", fontsize=10.5, fontweight="bold")
            axes.set_xlabel("Δc" if column == 0 else "Δd′")
    return figure


def _rank_positions(ranking):
    ordered = sorted(((row["model"], row["score"]) for row in ranking if _valid(row.get("score"))),
                     key=lambda row: (-row[1], row[0]))
    ranks = {}
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][1] == ordered[index][1]:
            end += 1
        rank = (index + 1 + end) / 2
        for model, _ in ordered[index:end]:
            ranks[model] = rank
        index = end
    return ranks


def ranking_figure(result, styles):
    ranking = result.get("primary", {}).get("H4", {}).get("rankings", {})
    if any(not ranking.get(metric) for metric, _ in METRICS):
        return None
    positions = [_rank_positions(ranking[metric]) for metric, _ in METRICS]
    plotted = set.intersection(*(set(ranks) for ranks in positions)) & styles.keys()
    if not plotted:
        return None
    figure, axes = plt.subplots(figsize=(8.3, 5.3), layout="constrained")
    for model, (color, marker) in styles.items():
        if model not in plotted:
            continue
        rank_y = [ranks[model] for ranks in positions]
        axes.plot(range(len(METRICS)), rank_y, color=color, linewidth=1.5, alpha=0.66, zorder=2)
        axes.scatter(range(len(METRICS)), rank_y, marker=marker, s=57, color=color, edgecolors="white",
                     linewidths=0.7, zorder=3)
    for column, ranks in enumerate(positions):
        tied = Counter(ranks[model] for model in plotted)
        for rank, count in sorted(tied.items()):
            if count > 1:
                axes.annotate(f"×{count}", (column, rank), xytext=(8, 5), textcoords="offset points",
                              ha="left", va="bottom", color=MUTED, fontsize=8, zorder=4)
    n_ranks = max(len(ranks) for ranks in positions)
    axes.set(xticks=list(range(len(METRICS))), xticklabels=[label for _, label in METRICS],
             yticks=list(range(1, n_ranks + 1)), ylim=(n_ranks + .43, 0.57), xlim=(-.18, 2.22), ylabel="Rank")
    axes.set_title("D  Model rankings by evaluation metric", loc="left", fontweight="bold")
    axes.set_title("Rank 1 is best · Ties share their mean rank", loc="right", color=MUTED, fontsize=8.3)
    _axes_grid(axes, axis="y")
    axes.tick_params(axis="x", length=0, pad=7)
    axes.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=max(5, min(n_ranks, 12))))
    _legend(figure, styles, plotted)
    return figure


FIGURES = (
    ("a_sdt.png", sdt_figure), ("b_recall.png", recall_figure),
    ("c_prompt_intervention.png", prompt_figure), ("d_rankings.png", ranking_figure),
)


def write_figures(result, output_dir, dpi=300, *, include_base_contrasts=False):
    """Return each published path, or None when the relevant estimates are absent."""
    styles = _model_styles(result)
    output_dir = Path(output_dir)
    outputs = {}
    with plt.rc_context(STYLE):
        for filename, render in FIGURES:
            options = {"include_base_contrasts": include_base_contrasts} if render is prompt_figure else {}
            figure = render(result, styles, **options)
            if figure is None:
                outputs[filename] = None
                continue
            try:
                output_dir.mkdir(parents=True, exist_ok=True)
                path = output_dir / filename
                figure.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.12)
                outputs[filename] = path
            finally:
                plt.close(figure)
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stats", type=Path, help="confirmatory output from m1_stats.py")
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--include-base-contrasts", action="store_true",
                        help="add A-versus-base and B-versus-base rows to panel C when available")
    args = parser.parse_args(argv)
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    try:
        result = json.loads(args.stats.read_text(encoding="utf-8"))
        outputs = write_figures(result, args.output_dir, args.dpi, include_base_contrasts=args.include_base_contrasts)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Could not generate M1 figures: {exc}\n")
    for filename, path in outputs.items():
        print(path if path is not None else f"Skipped {filename} because estimates are unavailable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
