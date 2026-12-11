# Step 8: figures of the network analysis (training, diffusion, self-attack)
import numpy as np, json
from matplotlib.colors import LogNorm
from common import *
from activation import table, random_theta, ddt_max_xor
A = json.load(open("out/activation.json")); D = json.load(open("out/diffusion.json")); T = json.load(open("out/attacks.json"))

# ---------- training ----------
h = np.array(A["history"])
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.3), gridspec_kw={"width_ratios": [1.25, 1, 1]})
ax = axs[0]
ax.plot(h[:, 0], h[:, 3], color=C2, lw=0.6, alpha=0.8, label="population median")
ax.plot(h[:, 0], h[:, 1], color=C1, lw=1.4, label="best")
ax.axhline(np.mean([v for v in [A["random_perm_mean"]["DU_xor"] + A["random_perm_mean"]["DU_add"] + (2 * (128 - A["random_perm_mean"]["NL"])) / 8]]), color="0.4", lw=0.7, ls="--")
ax.text(h[-1, 0], 29.6, "random permutation (mean)", fontsize=6.5, ha="right", va="bottom", color="0.3")
ax.set_xlabel("Generation"); ax.set_ylabel("Training loss $J(\\sigma)$"); ax.set_xlim(0, h[-1, 0]); ax.set_ylim(20, 80)
ax.legend(frameon=False, fontsize=7, loc="center right"); ax.set_title("(a) Training curve", fontsize=8.5)
rng = np.random.default_rng(7); s_un = table(random_theta(rng)); s_tr = table(tuple(A["theta"]))
ax = axs[1]
for s_, lab, c in ((s_un, "untrained (random $\\theta$)", C2), (s_tr, "trained", C1)):
    du, cnt = ddt_max_xor(s_); v = np.bincount(cnt.ravel())
    ax.semilogy(np.arange(len(v))[v > 0], v[v > 0], "o-", ms=2.5, lw=0.9, color=c, label=f"{lab}, max {du}")
ax.set_xlabel("DDT entry value"); ax.set_ylabel("Number of entries"); ax.legend(frameon=False, fontsize=6.6)
ax.set_title("(b) Spread of the difference table", fontsize=8.5); ax.set_xlim(-1, 75)
ax = axs[2]
ax.scatter(np.arange(256), s_un, s=2.0, color="0.7", lw=0, label="untrained")
ax.scatter(np.arange(256), s_tr, s=2.5, color=C1, lw=0, label="trained")
ax.set_xlim(0, 255); ax.set_ylim(0, 255); ax.set_xlabel("$t$"); ax.set_ylabel("$\\sigma(t)$")
ax.legend(frameon=True, framealpha=0.95, edgecolor="0.7", fontsize=6.6, loc="upper right", markerscale=3)
ax.set_title("(c) Activation $\\sigma$", fontsize=8.5)
fig.subplots_adjust(wspace=0.38, left=0.07, right=0.99, bottom=0.2, top=0.88); savefig(fig, "fig_training")

# ---------- diffusion ----------
fig = plt.figure(figsize=(W2, 2.6)); gs = fig.add_gridspec(2, 4, width_ratios=[2.2, 1, 1, 0.05], wspace=0.25, hspace=0.35)
ax = fig.add_subplot(gs[:, 0]); lay = np.arange(0, 5)
cur = [("proposed_256", "AG(2,256), proposed", C1, "o"), ("proposed_512", "AG(2,512), proposed", C3, "s"),
       ("abl_random_hypergraph", "random hypergraph", C2, "^"), ("abl_same_class", "same slope in every layer", C4, "v")]
for k, lab, c, m in cur:
    y = [100 * (1 / (256 * 256) if "512" not in k else 1 / (512 * 512))] + [100 * v for v in D[k]["pix_mean"]]
    ax.semilogy(lay, y, marker=m, color=c, lw=1.1 if '256' not in k else 2.2, ms=4 if '256' not in k else 6.5, label=lab, mfc='white' if '256' in k else c, zorder=3 if '256' in k else 2, alpha=0.95)
b = D["proposed_256"]["bound_frac"] * 100
ax.plot([1.75, 2.25], [b, b], color="k", lw=1.2); ax.annotate("Theorem 1 bound (98.4%)", xy=(2, b), xytext=(2.35, 12), fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.6))
ax.set_xlabel("Layer"); ax.set_ylabel("Changed pixels (%)"); ax.set_xticks(lay); ax.set_ylim(1e-4, 300)
ax.legend(frameon=False, fontsize=6.8, loc="lower right"); ax.set_title("(a) Growth of a one-value change", fontsize=8.5)
M = np.load("out/diffusion_masks.npz")
for r, (key, nm) in enumerate((("plane", "plane"), ("random", "random"))):
    for c in range(2):
        a = fig.add_subplot(gs[r, 1 + c]); m = M[key][c].reshape(256, 256)
        a.imshow(m, cmap="Greys", vmin=0, vmax=1, interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"({'bcde'[r*2+c]}) {nm}, layer {c+1}: {100*m.mean():.1f}%", fontsize=7.5)
fig.subplots_adjust(left=0.07, right=0.99, bottom=0.16, top=0.9); savefig(fig, "fig_diffusion")

# ---------- self-attack ----------
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.25))
d = T["diff_16"]; lay = np.arange(1, 5)
ax = axs[0]; ax.semilogy(lay, d["chi2_mean"], "o-", color=C1, ms=4, lw=1.1, label="mean over 768 bytes")
ax.semilogy(lay, d["chi2_max"], "s--", color=C2, ms=3.5, lw=0.9, label="maximum")
ax.axhline(255, color="k", lw=0.6, ls=":"); ax.text(2.6, 255 * 1.6, "ideal value 255", fontsize=6.5)
ax.set_xticks(lay); ax.set_xlabel("Layers"); ax.set_ylabel("$\\chi^2$ of output differences"); ax.legend(frameon=False, fontsize=6.8)
ax.set_title("(a) Differential distinguisher", fontsize=8.5)
ax = axs[1]; fr = 100 * np.array(d["frac_reject_1pct"])
ax.bar(lay, fr, 0.55, color=C1)
for xi, v in zip(lay, fr): ax.text(xi, v * 1.15, f"{v:.1f}%", ha="center", fontsize=6.5)
ax.axhline(1, color="k", lw=0.6, ls="--"); ax.text(2.5, 0.5, "1% expected for random data", fontsize=6.5, ha="center")
ax.set_yscale("log"); ax.set_ylim(0.3, 300); ax.set_xticks(lay); ax.set_xlabel("Layers"); ax.set_ylabel("Bytes failing the test (%)")
ax.set_title("(b) Bytes rejected at the 1% level", fontsize=8.5)
ax = axs[2]; x = np.arange(1, 5); wdt = 0.38
ax.bar(x - wdt / 2, T["linrel_no_node_map"], wdt, color=C2, label="without node map")
ax.bar(x + wdt / 2, np.maximum(T["linrel_full"], 0), wdt, color=C1, label="proposed")
for xi, v in zip(x, T["linrel_no_node_map"]): ax.text(xi - wdt / 2, v + 0.5, str(v), ha="center", fontsize=6.5)
for xi, v in zip(x, T["linrel_full"]): ax.text(xi + wdt / 2, v + 0.5, str(v), ha="center", fontsize=6.5)
ax.set_xticks(x); ax.set_xlabel("Layers"); ax.set_ylabel("Linear relations found"); ax.set_ylim(0, 28)
ax.legend(frameon=False, fontsize=6.8); ax.set_title("(c) GF(2) relations, $8\\times8$ image", fontsize=8.5)
fig.tight_layout(w_pad=0.6); savefig(fig, "fig_attack")
print("analysis figures done")
