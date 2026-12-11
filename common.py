# Common settings: plot style, test images and basic measures
import numpy as np, matplotlib, os
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams.update({
 "font.family":"serif","font.serif":["STIXGeneral","DejaVu Serif"],"mathtext.fontset":"stix",
 "font.size":9,"axes.labelsize":10,"axes.titlesize":10,"legend.fontsize":8,
 "xtick.direction":"in","ytick.direction":"in","xtick.top":True,"ytick.right":True,
 "axes.linewidth":0.8,"savefig.dpi":600,"savefig.bbox":"tight","figure.dpi":150})
C1, C2, C3, C4, C5 = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"   # Okabe-Ito (colour-blind safe)
RGBC = ["#CC3311", "#009E73", "#0077BB"]
W2 = 7.16   # double-column width (inches)
W1 = 3.5    # single-column width
NAMES = ["Peppers", "Baboon", "Airplane", "Fruits"]

def savefig(fig, name, out="figs/"):
    os.makedirs(out, exist_ok=True)
    fig.savefig(out + name + ".pdf"); fig.savefig(out + name + ".png", dpi=600)
    plt.close(fig)

def load(name):
    return np.array(Image.open(f"imgs/{name}.png").convert("RGB"))

def npcr_uaci(a, b):
    a = a.astype(np.int16); b = b.astype(np.int16)
    return float(100*np.mean(a != b)), float(100*np.mean(np.abs(a-b))/255)

def entropy(ch):
    h = np.bincount(ch.ravel(), minlength=256)/ch.size; h = h[h > 0]
    return float(-(h*np.log2(h)).sum())

def corr_all(ch):
    ch = ch.astype(float)
    pairs = {"H": (ch[:, :-1], ch[:, 1:]), "V": (ch[:-1, :], ch[1:, :]), "D": (ch[:-1, :-1], ch[1:, 1:])}
    return {k: float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) for k, (a, b) in pairs.items()}

def chisq(ch):
    o = np.bincount(ch.ravel(), minlength=256); e = ch.size/256
    return float(((o-e)**2/e).sum())

def bit_diff(a, b):
    """Fraction of differing bits between two uint8 arrays."""
    return float(np.unpackbits(np.bitwise_xor(a, b).ravel()).mean())
