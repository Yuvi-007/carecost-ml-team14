"""Figures used in the README and notebooks."""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_curve
from sklearn.tree import plot_tree

from .config import FIGURES

BLUE, ORANGE, GREY = "#2563a8", "#d9722b", "#8a8f98"
matplotlib.rcParams.update({"figure.dpi": 110, "axes.spines.top": False,
                            "axes.spines.right": False, "font.size": 10})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    return fig


def target_skew(claim):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].hist(claim, bins=80, color=BLUE)
    ax[0].set(title=f"Raw claim (skew {claim.skew():.1f})", xlabel="Rs thousand", ylabel="Members")
    logs = np.log(claim)
    ax[1].hist(logs, bins=60, color=BLUE)
    ax[1].set(title=f"Log of claim (skew {logs.skew():.1f})", xlabel="log(Rs thousand)")
    return fig


def smoker_bmi(X, claim):
    fig, ax = plt.subplots(figsize=(7, 4))
    for value, colour in (("no", GREY), ("yes", ORANGE)):
        m = X["smoker"] == value
        ax.scatter(X.loc[m, "bmi"], claim[m], s=7, alpha=0.5, color=colour, label=f"smoker: {value}")
    ax.axvline(30, color="black", lw=1, ls="--")
    ax.set(yscale="log", xlabel="BMI (dashed line: 30)", ylabel="Claim, Rs thousand (log scale)",
           title="Claims jump when smoking and obesity combine")
    ax.legend(frameon=False)
    return fig


def roc(curves, y):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for i, (name, prob, auc) in enumerate(curves):
        fpr, tpr, _ = roc_curve(y, prob)
        ax.plot(fpr, tpr, lw=1.6, color=plt.cm.tab10(i), label=f"{name} ({auc:.3f})")
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
    ax.set(xlabel="False positive rate", ylabel="Recall (true positive rate)",
           title="ROC, out-of-fold predictions")
    ax.legend(frameon=False, fontsize=8, title="Mean fold AUC", title_fontsize=8)
    return fig


def confusion(y, prob, threshold):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(confusion_matrix(y, prob >= threshold),
                           display_labels=["Not hospitalised", "Hospitalised"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Final classifier at threshold {threshold:.3f}")
    ax.tick_params(axis="y", labelrotation=90)
    return fig


def threshold_curve(grid, scores, chosen):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(grid, scores, color=BLUE)
    ax.axvline(chosen, color=ORANGE, ls="--", label=f"chosen: {chosen:.3f}")
    ax.set(xlabel="Threshold", ylabel="F2 (out-of-fold)", title="Choosing the cut-off")
    ax.legend(frameon=False)
    return fig


def residuals(y, pred):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].scatter(pred, y, s=7, alpha=0.4, color=BLUE)
    top = max(y.max(), pred.max())
    ax[0].plot([5, top], [5, top], color="black", lw=1)
    ax[0].set(xscale="log", yscale="log", xlabel="Predicted", ylabel="Actual",
              title="Actual vs predicted (Rs thousand, log scales)")
    ax[1].scatter(pred, y - pred, s=7, alpha=0.4, color=BLUE)
    ax[1].axhline(0, color="black", lw=1)
    ax[1].set(xscale="log", xlabel="Predicted", ylabel="Actual minus predicted",
              title="Residuals grow with the size of the claim")
    return fig


def bars(series, title, xlabel):
    series = series.sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(series) + 1.2))
    ax.barh(series.index, series.values, color=BLUE)
    ax.set(title=title, xlabel=xlabel)
    return fig


def learning_curves(pairs, xlabel):
    """pairs: list of (title, estimator with train_curve_/stop_curve_, best, loss name)."""
    fig, ax = plt.subplots(1, len(pairs), figsize=(5.5 * len(pairs), 3.8), squeeze=False)
    for a, (title, est, best, loss) in zip(ax[0], pairs):
        steps = np.arange(1, len(est.train_curve_) + 1)
        a.plot(steps, est.train_curve_, color=BLUE, label="training part")
        a.plot(steps, est.stop_curve_, color=ORANGE, label="held-back part")
        a.axvline(best, color="black", lw=1, ls="--", label=f"stopped at {best}")
        a.set(title=title, xlabel=xlabel, ylabel=loss)
        a.legend(frameon=False)
    return fig


def tree(model, names, title, class_names=None):
    fig, ax = plt.subplots(figsize=(15, 6))
    plot_tree(model, feature_names=list(names), class_names=class_names, max_depth=2,
              filled=True, rounded=True, fontsize=9, ax=ax, precision=2)
    ax.set_title(title)
    return fig
