"""Draws the result figures of an experiment grid.

Colours follow fixed categorical slots, so an entity keeps its colour in every figure: the
agent with prediction-market signals, the agent without them and each baseline always use
the same hue.

Every text in a figure comes from ``TEXTS`` in the chosen language (``"en"`` or ``"es"``);
the Spanish figures also write decimals with a comma, as the thesis does.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402

from tfm import config  # noqa: E402

CATEGORICAL = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
NEUTRAL = "#9c9c9c"
CASH_COLOUR = "#d4d4d4"
SERIES_COLOURS = {
    "pm": CATEGORICAL[0],
    "px": CATEGORICAL[1],
    "equal_weight": CATEGORICAL[2],
    "min_variance": CATEGORICAL[3],
    "buy_and_hold": NEUTRAL,
}
LANGUAGES: tuple[str, ...] = ("en", "es")
DEFAULT_LANGUAGE = "en"
TEXTS: dict[str, dict[str, str]] = {
    "en": {
        "pm": "Agent, prices + Polymarket",
        "px": "Agent, prices only",
        "equal_weight": "Equal weight",
        "min_variance": "Minimum variance",
        "buy_and_hold": "Buy and hold",
        "panel": "{algo}, reward {reward}",
        "value": "Value of 1 invested",
        "sharpe": "Annualised Sharpe ratio",
        "weight": "Weight",
        "episode_reward": "Episode reward",
        "progress": "Training progress (%)",
        "CASH": "CASH",
    },
    "es": {
        "pm": "Agente, precios + Polymarket",
        "px": "Agente, solo precios",
        "equal_weight": "Pesos iguales (1/N)",
        "min_variance": "Mínima varianza",
        "buy_and_hold": "Comprar y mantener",
        "panel": "{algo}, recompensa {reward}",
        "value": "Valor de 1 invertido",
        "sharpe": "Ratio de Sharpe anualizado",
        "weight": "Peso",
        "episode_reward": "Recompensa por episodio",
        "progress": "Progreso del entrenamiento (%)",
        "CASH": "Efectivo",
    },
}
# English series labels, kept for callers that predate the language option.
SERIES_LABELS = {key: TEXTS["en"][key] for key in SERIES_COLOURS}
# Cash takes a light neutral so that the unallocated share reads as background, not as an asset.
ASSET_COLOURS = dict(
    zip(config.RISKY_ASSETS, CATEGORICAL[: len(config.RISKY_ASSETS)], strict=True)
) | {config.CASH: CASH_COLOUR}
LINE_WIDTH = 1.6
FIGURE_DPI = 200
PANEL_SIZE_IN = (4.2, 2.8)
WEIGHTS_COLUMNS = 2


class _CommaFormatter(ScalarFormatter):
    """Formats tick labels like ``ScalarFormatter`` but with a decimal comma."""

    def __call__(self, x: float, pos: int | None = None) -> str:
        """Returns the tick label of ``x`` with its decimal point turned into a comma."""
        return super().__call__(x, pos).replace(".", ",")


def text(key: str, lang: str = DEFAULT_LANGUAGE, **fields: str) -> str:
    """Returns a figure text in the chosen language.

    Args:
        key: Entry of ``TEXTS``.
        lang: Language code, one of ``LANGUAGES``.
        **fields: Values for the placeholders of the entry, if any.

    Returns:
        The text with its placeholders filled in.

    Raises:
        ValueError: If the language is not supported.
    """
    if lang not in TEXTS:
        raise ValueError(f"Unsupported figure language {lang!r}; expected one of {LANGUAGES}")
    return TEXTS[lang][key].format(**fields)


def _localise_y(axis: plt.Axes, lang: str) -> None:
    """Writes the y tick labels with a decimal comma when the language is Spanish.

    Args:
        axis: Axes whose y ticks are formatted.
        lang: Language code.
    """
    if lang == "es":
        axis.yaxis.set_major_formatter(_CommaFormatter())


def apply_style() -> None:
    """Sets recessive axes, light grid lines and text colours for every figure."""
    plt.rcParams.update(
        {
            "axes.edgecolor": NEUTRAL,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlesize": 10,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "font.size": 8,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "text.color": TEXT_PRIMARY,
            "savefig.bbox": "tight",
        }
    )


def save(figure: plt.Figure, out_dir: Path, name: str) -> None:
    """Writes a figure as PDF (for the thesis) and PNG (for quick viewing), then closes it.

    Args:
        figure: Figure to save.
        out_dir: Destination folder.
        name: File name without extension.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_dir / f"{name}.pdf")
    figure.savefig(out_dir / f"{name}.png", dpi=FIGURE_DPI)
    plt.close(figure)


def _value(returns: pd.Series) -> pd.Series:
    """Converts daily returns into a value path starting at 1.

    Args:
        returns: Daily net returns.

    Returns:
        Cumulative value of one unit invested before the first day.
    """
    return (1.0 + returns).cumprod()


def _fold_boundaries(axis: plt.Axes, folds: pd.Series) -> None:
    """Marks the first day of every fold after the first with a faint vertical line.

    Args:
        axis: Axes to draw on.
        folds: Fold label of every date.
    """
    starts = folds[folds != folds.shift()].index[1:]
    for start in starts:
        axis.axvline(start, color=GRID, linewidth=0.8, zorder=0)


def equity_grid(
    ensemble: pd.DataFrame,
    folds: pd.Series,
    algos: list[str],
    rewards: list[str],
    variants: list[str],
    baselines: tuple[str, ...],
    lang: str = DEFAULT_LANGUAGE,
) -> plt.Figure:
    """Draws the stitched out-of-sample value of every agent configuration and baseline.

    One panel per algorithm and reward shows the seed ensembles of the agent variants
    together with the same baselines, so panels are directly comparable.

    Args:
        ensemble: Seed-ensemble daily returns, columns named by
            :func:`tfm.report.strategy_label`.
        folds: Fold label of every date.
        algos: Algorithms (rows).
        rewards: Reward kinds (columns).
        variants: Agent variants drawn in each panel.
        baselines: Baselines drawn in each panel.
        lang: Language of the figure texts.

    Returns:
        The figure.
    """
    width, height = PANEL_SIZE_IN
    figure, axes = plt.subplots(
        len(algos),
        len(rewards),
        figsize=(width * len(rewards), height * len(algos)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for row, algo in enumerate(algos):
        for col, reward in enumerate(rewards):
            axis = axes[row, col]
            _fold_boundaries(axis, folds)
            for baseline in baselines:
                axis.plot(
                    _value(ensemble[baseline]),
                    color=SERIES_COLOURS[baseline],
                    linewidth=LINE_WIDTH,
                    label=text(baseline, lang),
                )
            for variant in variants:
                axis.plot(
                    _value(ensemble[f"{algo.upper()}-{reward}-{variant}"]),
                    color=SERIES_COLOURS[variant],
                    linewidth=LINE_WIDTH,
                    label=text(variant, lang),
                )
            axis.axhline(1.0, color=NEUTRAL, linewidth=0.8, zorder=1)
            axis.set_title(text("panel", lang, algo=algo.upper(), reward=reward))
            _localise_y(axis, lang)
            if col == 0:
                axis.set_ylabel(text("value", lang))
    for axis in axes[-1]:
        axis.tick_params(axis="x", labelrotation=30)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.03))
    figure.tight_layout()
    return figure


def fold_sharpe(
    table: pd.DataFrame, groups: dict[str, list[str]], lang: str = DEFAULT_LANGUAGE
) -> plt.Figure:
    """Draws the mean test Sharpe ratio per fold for groups of strategies.

    Args:
        table: Output of :func:`tfm.report.fold_table` (strategies by folds).
        groups: Display series mapped to the strategies they average; keys must be in
            ``SERIES_COLOURS``.
        lang: Language of the figure texts.

    Returns:
        The figure.
    """
    figure, axis = plt.subplots(figsize=(PANEL_SIZE_IN[0] * 1.6, PANEL_SIZE_IN[1]))
    positions = np.arange(len(table.columns))
    for key, members in groups.items():
        values = table.loc[members].mean()
        axis.plot(
            positions,
            values.to_numpy(),
            color=SERIES_COLOURS[key],
            linewidth=LINE_WIDTH,
            marker="o",
            markersize=5,
            label=text(key, lang),
        )
    axis.axhline(0.0, color=NEUTRAL, linewidth=0.8)
    fold_labels = [str(fold) for fold in table.columns]
    if lang == "es":
        # Spanish names quarters "trimestres": 2025Q1 becomes 2025T1, as in the thesis.
        fold_labels = [re.sub(r"^(\d{4})Q(\d)$", r"\1T\2", label) for label in fold_labels]
    axis.set_xticks(positions, fold_labels)
    axis.set_ylabel(text("sharpe", lang))
    _localise_y(axis, lang)
    axis.legend(loc="upper center", ncol=len(groups), bbox_to_anchor=(0.5, 1.15))
    figure.tight_layout()
    return figure


def weights_area(
    panels: dict[str, pd.DataFrame],
    folds: pd.Series,
    lang: str = DEFAULT_LANGUAGE,
    ncols: int = WEIGHTS_COLUMNS,
) -> plt.Figure:
    """Draws the executed portfolio weights over time as stacked areas.

    Panels fill a grid row by row, so four panels in two columns fit on one page.

    Args:
        panels: Panel title mapped to daily weights (one column per portfolio asset).
        folds: Fold label of every date.
        lang: Language of the axis and legend texts (panel titles come translated).
        ncols: Number of panel columns.

    Returns:
        The figure.
    """
    width, height = PANEL_SIZE_IN
    ncols = min(ncols, len(panels))
    nrows = -(-len(panels) // ncols)
    figure, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(width * ncols, height * nrows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for axis in axes.flat[len(panels) :]:
        axis.set_visible(False)
    for axis, (title, weights) in zip(axes.flat, panels.items(), strict=False):
        axis.stackplot(
            weights.index,
            weights.T.to_numpy(),
            colors=[ASSET_COLOURS[a] for a in weights.columns],
            labels=[text(a, lang) if a == config.CASH else a for a in weights.columns],
            edgecolor="white",
            linewidth=0.3,
        )
        _fold_boundaries(axis, folds)
        axis.set_ylim(0.0, 1.0)
        axis.set_ylabel(text("weight", lang))
        axis.label_outer()
        _localise_y(axis, lang)
        axis.set_title(title)
        axis.grid(False)
        axis.tick_params(axis="x", labelrotation=30)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.05))
    figure.tight_layout()
    return figure


def learning_grid(
    curves: pd.DataFrame, algos: list[str], rewards: list[str], lang: str = DEFAULT_LANGUAGE
) -> plt.Figure:
    """Draws mean training episode reward against training progress.

    Rewards have different scales, so panels share the x axis only.

    Args:
        curves: Output of :func:`tfm.report.learning_curves`.
        algos: Algorithms (rows).
        rewards: Reward kinds (columns).
        lang: Language of the figure texts.

    Returns:
        The figure.
    """
    width, height = PANEL_SIZE_IN
    figure, axes = plt.subplots(
        len(algos),
        len(rewards),
        figsize=(width * len(rewards), height * len(algos)),
        sharex=True,
        squeeze=False,
    )
    for row, algo in enumerate(algos):
        for col, reward in enumerate(rewards):
            axis = axes[row, col]
            subset = curves[(curves["algo"] == algo) & (curves["reward"] == reward)]
            for variant, group in subset.groupby("variant"):
                colour = SERIES_COLOURS[variant]
                axis.plot(
                    group["progress"] * 100,
                    group["mean"],
                    color=colour,
                    linewidth=LINE_WIDTH,
                    label=text(variant, lang),
                )
                axis.fill_between(
                    group["progress"] * 100,
                    group["mean"] - group["std"],
                    group["mean"] + group["std"],
                    color=colour,
                    alpha=0.15,
                    linewidth=0,
                )
            axis.set_title(text("panel", lang, algo=algo.upper(), reward=reward))
            _localise_y(axis, lang)
            if col == 0:
                axis.set_ylabel(text("episode_reward", lang))
            if row == len(algos) - 1:
                axis.set_xlabel(text("progress", lang))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.03))
    figure.tight_layout()
    return figure
