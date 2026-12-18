"""Figure style. Colour always follows the method, never its rank."""
import matplotlib as mpl
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
COLOR = {"FaceNet cosine": BLUE, "FaceNet + LR": ORANGE, "ArcFace cosine": AQUA,
         "ArcFace + LR": YELLOW, "Siamese CNN": MAGENTA, "FaceNet fine-tuned": GREEN}
MARK = {"FaceNet cosine": "o", "FaceNet + LR": "s", "ArcFace cosine": "^",
        "ArcFace + LR": "D", "Siamese CNN": "v", "FaceNet fine-tuned": "P"}

mpl.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 2, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, path):
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.show()
