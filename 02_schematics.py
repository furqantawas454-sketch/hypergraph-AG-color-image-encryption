# Step 2: explanatory figures (hypergraph and message passing, the affine plane AG(2,4),
# the conservative hyperedge layer, the message network and the encryption flowchart)
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, FancyArrowPatch
from scipy.spatial import ConvexHull
from common import *
from cipher import gf_mul

OK = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]

def arrow(ax, p, q, color="k", lw=0.9, style="-|>", ms=8, rad=0.0, z=2, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, linestyle=ls, shrinkA=0, shrinkB=0))

def box(ax, xy, w, h, text, fc="#EAF2FA", ec="#2B5D8A", fs=8, lw=0.8, z=3):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=lw, zorder=z))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=z + 1)

def hull(ax, pts, color, pad=0.28, alpha=0.18):
    pts = np.array(pts, float); ring = []
    for p in pts:
        for t in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            ring.append(p + pad * np.array([np.cos(t), np.sin(t)]))
    ring = np.array(ring); h = ConvexHull(ring)
    ax.add_patch(Polygon(ring[h.vertices], closed=True, fc=color, ec=color, alpha=alpha, lw=0))
    ax.add_patch(Polygon(ring[h.vertices], closed=True, fc="none", ec=color, lw=1.0, alpha=0.9))

# ---------------- Figure: graph vs hypergraph and hypergraph message passing ----------------
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.35), gridspec_kw={"width_ratios": [1, 1, 1.35]})
V = {1: (0, 2), 2: (1.2, 2.5), 3: (2.3, 1.9), 4: (0.4, 0.9), 5: (1.5, 1.1), 6: (2.6, 0.6), 7: (1.0, 0.0)}
E = [(1, 2), (2, 3), (1, 4), (2, 5), (3, 5), (4, 5), (5, 6), (4, 7), (5, 7)]
ax = axs[0]
for a, b in E: ax.plot(*zip(V[a], V[b]), color="0.45", lw=1.0, zorder=1)
for k, (x, y) in V.items():
    ax.add_patch(Circle((x, y), 0.2, fc="white", ec="k", lw=0.8, zorder=3)); ax.text(x, y, f"$v_{k}$", ha="center", va="center", fontsize=7, zorder=4)
ax.set_title("(a) Graph: an edge joins two nodes", fontsize=8.5)
ax = axs[1]
HE = {"$e_1$": [1, 2, 3], "$e_2$": [2, 4, 5, 7], "$e_3$": [3, 5, 6]}
for (nm, mem), col in zip(HE.items(), OK):
    hull(ax, [V[m] for m in mem], col, pad=0.34)
    cx, cy = np.mean([V[m] for m in mem], 0)
lab = {"$e_1$": (1.1, 2.95), "$e_2$": (-0.25, 0.15), "$e_3$": (2.95, 1.45)}
for (nm, mem), col in zip(HE.items(), OK): ax.text(*lab[nm], nm, color=col, fontsize=8.5, ha="center", va="center", weight="bold")
for k, (x, y) in V.items():
    ax.add_patch(Circle((x, y), 0.2, fc="white", ec="k", lw=0.8, zorder=3)); ax.text(x, y, f"$v_{k}$", ha="center", va="center", fontsize=7, zorder=4)
ax.set_title("(b) Hypergraph: a hyperedge joins a set", fontsize=8.5)
for ax in axs[:2]:
    ax.set_xlim(-0.7, 3.3); ax.set_ylim(-0.6, 3.25); ax.set_aspect("equal"); ax.axis("off")
# (c) two-stage message passing
ax = axs[2]; ax.set_xlim(-0.2, 4.6); ax.set_ylim(-0.55, 3.25); ax.axis("off")
ys = np.linspace(2.9, 0.1, 7); xl, xm, xr = 0.25, 2.2, 4.15
inc = {0: [1, 2, 3], 1: [2, 4, 5, 7], 2: [3, 5, 6]}
ym = [2.45, 1.5, 0.55]
for i, y in enumerate(ys):
    ax.add_patch(Circle((xl, y), 0.17, fc="white", ec="k", lw=0.8, zorder=3)); ax.text(xl, y, f"$x_{i+1}$", ha="center", va="center", fontsize=6.5, zorder=4)
    ax.add_patch(Circle((xr, y), 0.17, fc="white", ec="k", lw=0.8, zorder=3)); ax.text(xr, y, f"$x_{i+1}'$", ha="center", va="center", fontsize=6.5, zorder=4)
for j, y in enumerate(ym):
    ax.add_patch(Polygon([(xm, y + 0.24), (xm + 0.24, y), (xm, y - 0.24), (xm - 0.24, y)], fc=OK[j], ec="k", lw=0.6, alpha=0.85, zorder=3))
    ax.text(xm, y, f"$m_{j+1}$", ha="center", va="center", fontsize=6.5, color="white", zorder=4)
    for v in inc[j]:
        ax.plot([xl + 0.17, xm - 0.24], [ys[v - 1], y], color=OK[j], lw=0.8, alpha=0.9, zorder=1)
        arrow(ax, (xm + 0.24, y), (xr - 0.19, ys[v - 1]), color=OK[j], lw=0.8, ms=6)
ax.text(xl, -0.42, "nodes", ha="center", fontsize=7.5); ax.text(xm, -0.42, "hyperedges", ha="center", fontsize=7.5)
ax.text(xr, -0.42, "updated nodes", ha="center", fontsize=7.5)
ax.text((xl + xm) / 2, 3.12, "node$\\to$hyperedge", ha="center", fontsize=7.2, style="italic")
ax.text((xm + xr) / 2, 3.12, "hyperedge$\\to$node", ha="center", fontsize=7.2, style="italic")
ax.set_title("(c) One hypergraph message-passing layer", fontsize=8.5, pad=8)
fig.tight_layout(w_pad=0.3); savefig(fig, "fig_hypergraph")

# ---------------- Figure: the affine plane AG(2,4) and its five parallel classes ----------------
q, k = 4, 2
labels = ["0", "1", r"$\alpha$", r"$\alpha^2$"]
fig, axs = plt.subplots(1, 6, figsize=(W2, 1.75))
A, B = np.meshgrid(np.arange(q), np.arange(q), indexing="ij"); A = A.ravel(); B = B.ravel()
for cls, ax in zip(range(q + 1), axs[:5]):
    lid = A if cls == q else B ^ gf_mul(cls, A, k)
    for c in range(q):
        m = lid == c
        ax.scatter(B[m], A[m], s=46, color=OK[c], edgecolor="k", lw=0.5, zorder=3)
        pts = sorted(zip(A[m], B[m]))
        ax.plot([p[1] for p in pts], [p[0] for p in pts], color=OK[c], lw=0.9, alpha=0.75, zorder=2)
    name = r"slope $\infty$" if cls == q else f"slope {labels[cls]}"
    ax.set_title(f"({'abcde'[cls]}) {name}", fontsize=8)
# (f) two lines of different classes meet in one point
ax = axs[5]
l1 = (B ^ gf_mul(2, A, k)) == 1; l2 = A == 2
ax.scatter(B, A, s=30, color="0.85", edgecolor="0.5", lw=0.4, zorder=2)
ax.scatter(B[l1], A[l1], s=46, color=OK[0], edgecolor="k", lw=0.5, zorder=3)
ax.scatter(B[l2], A[l2], s=46, color=OK[1], edgecolor="k", lw=0.5, zorder=3)
both = l1 & l2; ax.scatter(B[both], A[both], s=120, facecolor="none", edgecolor="k", lw=1.3, zorder=4)
ax.set_title("(f) two lines meet once", fontsize=8)
for ax in axs:
    ax.set_xlim(-0.6, 3.6); ax.set_ylim(-0.6, 3.6); ax.set_aspect("equal")
    ax.set_xticks(range(q)); ax.set_yticks(range(q)); ax.set_xticklabels(labels, fontsize=6); ax.set_yticklabels(labels, fontsize=6)
    ax.tick_params(length=2, pad=1); ax.invert_yaxis()
axs[0].set_ylabel("row $a$", fontsize=7.5)
for ax in axs: ax.set_xlabel("column $b$", fontsize=7.5, labelpad=1)
fig.tight_layout(w_pad=0.2); savefig(fig, "fig_plane")

# ---------------- Figure: the conservative hyperedge layer ----------------
fig, ax = plt.subplots(figsize=(W2, 2.55)); ax.set_xlim(-0.4, 14.6); ax.set_ylim(-0.25, 4.25); ax.axis("off")
n = 7; xs = np.arange(n) * 1.05 + 0.4; piv = 4
for i, x in enumerate(xs):
    col = "#FBE3D6" if i == piv else "white"
    ax.add_patch(FancyBboxPatch((x - 0.36, 0.05), 0.72, 0.5, boxstyle="round,pad=0.02", fc=col, ec="k", lw=0.8, zorder=3))
    ax.text(x, 0.3, f"$x_{i+1}$", ha="center", va="center", fontsize=8, zorder=4)
    ax.add_patch(FancyBboxPatch((x - 0.36, 3.55), 0.72, 0.5, boxstyle="round,pad=0.02", fc=col, ec="k", lw=0.8, zorder=3))
    ax.text(x, 3.8, f"$x_{i+1}'$", ha="center", va="center", fontsize=8, zorder=4)
ex, ey = 3.55, 1.65
ax.add_patch(Polygon([(ex, ey + 0.42), (ex + 0.55, ey), (ex, ey - 0.42), (ex - 0.55, ey)], fc=OK[0], ec="k", lw=0.8, zorder=3))
ax.text(ex, ey, "$e_L$", ha="center", va="center", color="white", fontsize=9, zorder=4)
for i, x in enumerate(xs):
    ax.plot([x, ex], [0.58, ey - 0.38], color=OK[0], lw=0.8, zorder=1)
for i, x in enumerate(xs):
    if i == piv: continue
    ax.add_patch(Circle((x, 2.95), 0.17, fc="white", ec=OK[2], lw=1.0, zorder=3)); ax.text(x, 2.95, "+", ha="center", va="center", fontsize=9, color=OK[2], zorder=4)
    arrow(ax, (ex, ey + 0.42), (x, 2.78), color=OK[2], lw=0.8, ms=6)
    arrow(ax, (x, 0.58), (x, 2.78), color="0.55", lw=0.6, ms=5, ls=(0, (2, 2)))
    arrow(ax, (x, 3.12), (x, 3.53), color="k", lw=0.7, ms=6)
xp = xs[piv]
ax.add_patch(Circle((xp, 2.95), 0.17, fc="white", ec=OK[1], lw=1.0, zorder=3)); ax.text(xp, 2.95, "+", ha="center", va="center", fontsize=9, color=OK[1], zorder=4)
arrow(ax, (xp, 0.58), (xp, 2.78), color="0.55", lw=0.6, ms=5, ls=(0, (2, 2)))
arrow(ax, (xp, 3.12), (xp, 3.53), color="k", lw=0.7, ms=6)
arrow(ax, (xs[-1] + 0.45, 2.05), (xp + 0.19, 2.93), color=OK[1], lw=0.9, ms=7, rad=0.35)
ax.text(xs[-1] + 0.5, 1.95, "pivot correction\n$-w_\\pi^{-1}\\sum_{p\\neq\\pi}w_p\\,\\phi_p(e_L)$", fontsize=7.2, color=OK[1], ha="left", va="top")
ax.text(ex + 0.65, ey - 0.05, "$e_L=\\sum_p w_p x_p$", fontsize=8, color=OK[0], va="center")
ax.text(0.15, 1.75, "messages\n$\\phi_p(e_L)$", fontsize=7.6, color=OK[2], ha="left")
ax.text(xp, -0.18, "pivot $\\pi$", ha="center", fontsize=7.5, color=OK[1])
# right-hand explanation
tx = 9.75
ax.text(tx, 3.95, "One hyperedge $L$ (a line of the plane)", fontsize=8.2, weight="bold", va="top")
lines = ["1. Aggregate: $e_L=\\sum_{p\\in L} w_p x_p$ (odd keyed $w_p$).",
         "2. Message: every node except the pivot",
         "    adds $\\phi_p(e_L)$ from the message network.",
         "3. Pivot: absorbs $-w_\\pi^{-1}\\sum w_p\\phi_p(e_L)$,",
         "    so the new sum $\\sum w_p x_p'$ equals $e_L$.",
         "4. Decryption recomputes $e_L$ from $x'$,",
         "    and subtracts the same messages."]
for i, s in enumerate(lines): ax.text(tx, 3.45 - 0.43 * i, s, fontsize=7.4, va="top")
fig.tight_layout(); savefig(fig, "fig_layer")

# ---------------- Figure: message network and node map ----------------
fig, ax = plt.subplots(figsize=(W2, 1.9)); ax.set_xlim(0, 14.4); ax.set_ylim(0, 3.2); ax.axis("off")
y1, y2 = 2.35, 0.75
chain1 = [("$e_L$", "#FFFFFF"), ("$\\oplus\\,k_p$", "#FDF0D5"), ("$A_1(\\cdot)+b_1$", "#EAF2FA"), ("$\\sigma$", "#E3F1EA"),
          ("$A_2(\\cdot)+b_2$", "#EAF2FA"), ("$\\sigma$", "#E3F1EA"), ("$A_3\\cdot$", "#EAF2FA"), ("$\\phi_p(e_L)$", "#FFFFFF")]
chain2 = [("$x_p$", "#FFFFFF"), ("$\\oplus\\,s_p$", "#FDF0D5"), ("$\\sigma$", "#E3F1EA"), ("$M\\cdot$", "#EAF2FA"), ("$x_p$ (next layer)", "#FFFFFF")]
def chain(items, y, x0, dx, w):
    xs = []
    for i, (t, fc) in enumerate(items):
        x = x0 + i * dx; xs.append(x); box(ax, (x, y), w if i not in (0, len(items) - 1) else w + 0.35, 0.62, t, fc=fc, fs=8.2)
    for a, b in zip(xs[:-1], xs[1:]): arrow(ax, (a + w / 2 + 0.03 + (0.17 if a == xs[0] else 0), y), (b - w / 2 - 0.03 - (0.17 if b == xs[-1] else 0), y), ms=7)
chain(chain1, y1, 1.3, 1.72, 1.12); chain(chain2, y2, 1.3, 2.4, 1.12)
ax.text(0.05, y1 + 0.55, "(a) message network (keyed MLP, width 3, RGB)", fontsize=8, va="bottom")
ax.text(0.05, y2 + 0.55, "(b) node map (after the messages are added)", fontsize=8, va="bottom")
ax.text(13.55, y2 - 0.62, "$A_i, M$: keyed $3\\times3$ matrices with odd determinant; $\\sigma$: trained activation, byte-wise", fontsize=7, ha="right")
fig.tight_layout(); savefig(fig, "fig_mlp")

# ---------------- Figure: encryption flowchart ----------------
fig, ax = plt.subplots(figsize=(W2, 3.3)); ax.set_xlim(0, 13.4); ax.set_ylim(0.55, 7.3); ax.axis("off")
KC, DC = "#FDF0D5", "#EAF2FA"
box(ax, (2.6, 6.55), 4.9, 0.7, "secret key $K$ (256 bits) + public nonce $\\nu$ (128 bits)", fc=KC, ec="#9C6B00", fs=7.8)
box(ax, (2.6, 5.35), 4.4, 0.8, "SHAKE-256$(K\\,\\|\\,\\nu\\,\\|\\,$tag$\\,\\|\\,$label$)$", fc=KC, ec="#9C6B00", fs=8)
box(ax, (2.6, 4.05), 4.4, 0.95, "secret embedding $\\pi$ of the pixels\ninto the plane AG$(2,q)$", fc=KC, ec="#9C6B00", fs=7.8)
box(ax, (2.6, 2.6), 4.4, 1.15, "per layer $\\ell$: parallel class (slope),\nweights $w$, pivots, node codes $k$,\nMLP $A_1,A_2,A_3,b_1,b_2$, node map $s, M$", fc=KC, ec="#9C6B00", fs=7.6)
box(ax, (2.6, 1.05), 4.4, 0.75, "trained activation $\\sigma$ (public, fixed)", fc="#E3F1EA", ec="#2E7D57", fs=7.8)
for a, b in ((6.2, 5.75), (4.95, 4.55), (3.55, 3.2)): arrow(ax, (2.6, a), (2.6, b), ms=8)
xr = 9.8
box(ax, (xr, 6.55), 3.6, 0.7, "colour image $P$, $H\\times W\\times3$", fc=DC, fs=8)
box(ax, (xr, 5.35), 3.6, 0.8, "embed: point $j$ holds pixel $\\pi(j)$\n(RGB vector per node)", fc=DC, fs=7.8)
box(ax, (xr, 3.85), 3.6, 1.25, "layer $\\ell$: conservative hyperedge\nmessage passing on the lines of\nclass $c_\\ell$, then node map", fc=DC, fs=7.8)
box(ax, (xr, 2.2), 3.6, 0.8, "un-embed: pixel $\\pi(j)$ gets point $j$", fc=DC, fs=7.8)
box(ax, (xr, 1.05), 3.6, 0.75, "cipher image $C$ and nonce $\\nu$", fc=DC, fs=8)
for a, b in ((6.2, 5.75), (4.95, 4.48), (3.22, 2.6), (1.8, 1.43)): arrow(ax, (xr, a), (xr, b), ms=8)
ax.annotate("", xy=(xr + 1.95, 4.25), xytext=(xr + 1.95, 3.45), arrowprops=dict(arrowstyle="-|>", color="k", lw=0.9, connectionstyle="arc3,rad=1.2"))
ax.text(xr + 2.45, 3.85, "$\\ell=1,\\dots,4$", fontsize=7.8, va="center")
arrow(ax, (4.8, 4.05), (xr - 1.8, 5.2), color="#9C6B00", lw=0.9, ms=8, ls=(0, (3, 2)))
arrow(ax, (4.8, 2.6), (xr - 1.8, 3.7), color="#9C6B00", lw=0.9, ms=8, ls=(0, (3, 2)))
arrow(ax, (4.8, 1.05), (xr - 1.8, 3.4), color="#2E7D57", lw=0.9, ms=8, ls=(0, (3, 2)))
arrow(ax, (4.8, 4.05), (xr - 1.8, 2.25), color="#9C6B00", lw=0.9, ms=8, ls=(0, (3, 2)))
ax.text(2.6, 7.08, "key side (once per key, nonce and size)", ha="center", fontsize=8, style="italic")
ax.text(xr, 7.08, "data side (one forward pass)", ha="center", fontsize=8, style="italic")
fig.tight_layout(); savefig(fig, "fig_flow")
print("schematics done")
