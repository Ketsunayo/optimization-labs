"""Общий вид графиков во всех ноутбуках"""
import matplotlib.pyplot as plt

NAVY, BLUE, SKY, ORANGE, TEAL, GRAY, RED = (
    "#13294b", "#2a6fb5", "#cfe0f1", "#e8742a", "#138a8a", "#9aa6b5", "#c8372d")

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 110, "figure.facecolor": "white",
    "font.size": 10.5, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlecolor": NAVY, "axes.labelcolor": "#5b6675", "axes.edgecolor": GRAY,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6ebf1", "axes.axisbelow": True,
    "xtick.color": "#5b6675", "ytick.color": "#5b6675", "legend.frameon": False,
})
