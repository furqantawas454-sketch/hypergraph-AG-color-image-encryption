# Step 9: 3D adjacent-pixel scatter plots (Peppers 512): each colour channel drawn on its own plane
import numpy as np
from PIL import Image
from common import *
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
OUT = "out/"
Z = np.load(OUT+"ciphers.npz")
P = load("Peppers_512"); C = Z["Peppers_512_C"]

rr = np.random.default_rng(5); NP = 3000
dirs = [("Horizontal", (0, 1), r"$P(x+1,y)$"), ("Vertical", (1, 0), r"$P(x,y+1)$"), ("Diagonal", (1, 1), r"$P(x+1,y+1)$")]
fig = plt.figure(figsize=(W2, 4.6))
for r, (I, lab) in enumerate(((P, "plain"), (C, "cipher"))):
    for k, (dn, (dy, dx), zl) in enumerate(dirs):
        ax = fig.add_subplot(2, 3, r*3+k+1, projection="3d")
        ys = rr.integers(0, 511, NP); xs = rr.integers(0, 511, NP)
        for ch in range(3):
            g = I[..., ch].astype(float)
            ax.scatter(g[ys, xs], np.full(NP, ch), g[ys+dy, xs+dx], s=0.6, color=RGBC[ch], alpha=0.6,
                       lw=0, depthshade=False, rasterized=True)
            frame = [[(0, ch, 0), (255, ch, 0), (255, ch, 255), (0, ch, 255)]]
            ax.add_collection3d(Poly3DCollection(frame, facecolor=RGBC[ch], alpha=0.04, edgecolor=RGBC[ch], lw=0.5))
        ax.set_xlim(0, 255); ax.set_ylim(-0.2, 2.2); ax.set_zlim(0, 255)
        ax.set_xticks([0, 100, 200]); ax.set_zticks([0, 100, 200]); ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["R", "G", "B"])
        ax.tick_params(labelsize=6, pad=-2)
        ax.set_xlabel(r"$P(x,y)$", fontsize=7, labelpad=-6); ax.set_ylabel("Channel", fontsize=7, labelpad=-8)
        ax.set_zlabel(zl, fontsize=7, labelpad=-5)
        ax.view_init(elev=16, azim=-50); ax.set_box_aspect((1.0, 1.6, 0.9), zoom=0.92)
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.pane.set_facecolor((1, 1, 1, 0)); a.pane.set_edgecolor("0.75"); a._axinfo["grid"]["linewidth"] = 0.3
        ax.set_title(f"({'abcdef'[r*3+k]}) {dn}, {lab}", fontsize=8.5, y=0.98)
fig.subplots_adjust(left=0.0, right=0.97, bottom=0.02, top=0.95, wspace=0.18, hspace=0.02)
fig.savefig("figs/fig_corr3d.pdf", bbox_inches="tight", pad_inches=0.08)
fig.savefig("figs/fig_corr3d.png", dpi=600, bbox_inches="tight", pad_inches=0.08)
