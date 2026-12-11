from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ART = ROOT / "artwork"
FIXED, REUSED = "#606A73", "#147589"
INK, REF = "#25282B", "#9AA4AA"
METRICS = {
    "Conditional": ("Choice accuracy", "#3E7397", "o"),
    "Spatial": ("Spatial selectivity", "#47494D", "s"),
    "Censored": ("RT", "#BB4C3F", "^"),
}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
    "xtick.major.size": 2.8, "ytick.major.size": 2.8, "legend.frameon": False,
    "svg.fonttype": "none", "pdf.fonttype": 42, "savefig.facecolor": "white",
})

def table(name):
    return pd.read_csv(DATA / f"{name}.csv", float_precision="round_trip")

def artwork(fig, rect, name):
    ax = fig.add_axes(rect)
    ax.imshow(plt.imread(ART / f"{name}.png"))
    ax.axis("off")
    return ax

def label(ax, letter, title=None):
    ax.text(-.13, 1.045, letter, transform=ax.transAxes, weight="bold", fontsize=10, va="bottom")
    if title:
        ax.set_title(title, loc="left", pad=6, fontsize=8.8)

def band(ax, x, values, color, *, center="median", **kwargs):
    low, high = np.quantile(values, [.25, .75], axis=0)
    middle = np.median(values, axis=0) if center == "median" else np.mean(values, axis=0)
    ax.fill_between(x, low, high, color=color, alpha=.16, linewidth=0)
    ax.plot(x, middle, color=color, lw=1.5, **kwargs)

def crossing(x, y, level):
    hit = np.flatnonzero(y >= level)
    if not hit.size:
        return np.nan
    j = hit[0]
    if j == 0:
        return x[0]
    return np.interp(level, y[j-1:j+1], x[j-1:j+1])

def gap_axes(ax, ymax):
    ax.set_xscale("function", functions=(np.log1p, np.expm1))
    ax.set(xlim=(0, 560), ylim=(-.06, ymax), xticks=[0, 2, 8, 32, 128, 512],
           yticks=np.arange(0, ymax, .5), xlabel="Novel feedback trials")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.axhline(.5, color=REF, lw=.65, ls=(0,(3,3)), zorder=0)
    ax.axhline(1, color="#CBCFD1", lw=.5, ls=":", zorder=0)

