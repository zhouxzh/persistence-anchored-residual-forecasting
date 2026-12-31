"""Diagnostic plots only. No automatic manuscript edits."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def render(root, folder):
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axes = plt.subplots(3, 2, figsize=(11, 10), sharex=True, layout="constrained")
    oracle = pd.read_csv(root / "bayes" / "bayesian_risk_reversal.csv")
    curves = pd.read_csv(folder / "exploratory_simultaneous_bands.csv")
    for pair, (design, group) in zip(axes, oracle.groupby("design")):
        for ax, info in zip(pair, ["known_grid", "full_mixture"]):
            data = group[group.information == info].sort_values("amplitude")
            risk = data.known_exact if info == "known_grid" else data.risk_difference
            ax.plot(data.amplitude, risk, "k--", label="Bayes reference", zorder=6)
            match = "shared_grid" if info == "known_grid" else info
            for model, s in curves[
                (curves.design == design) & (curves.information == match)
            ].groupby("model"):
                ax.plot(s.amplitude, s.estimate, label=model)
                ax.fill_between(s.amplitude, s.band_low, s.band_high, alpha=0.09)
            ax.axhline(0, color=".45", lw=0.8)
            ax.set_xscale("log")
            ax.set_title(design.replace("_", " ") + " / " + match.replace("_", " "))
    axes[0, 0].legend(fontsize=8)
    fig.supxlabel("Trend amplitude")
    fig.supylabel("Short minus long exposure MSE")
    fig.savefig(folder / "risk_curves.png", dpi=160)
    plt.close(fig)
    signs = pd.read_csv(root / "support" / "multiple_risk_reversals.csv")
    sample = signs[(signs.spacing == 20) & (signs.auxiliary_weight == 0.001)]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for ax, (word, series) in zip(axes.flat, sample.groupby("word")):
        ax.axhline(0, color="grey", lw=0.8)
        ax.scatter(
            series.amplitude,
            series.difference,
            c=["#00685a" if x == "+" else "#b35213" for x in word],
        )
        ax.set_title("Requested signs " + word)
    fig.supxlabel("Prespecified support point")
    fig.supylabel("Conditional risk difference")
    fig.savefig(folder / "support_signs.png", dpi=160)
    plt.close(fig)
