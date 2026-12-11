# Step 7: figures for the encryption results (uses the outputs of 04_security.py)
import numpy as np, json
from common import *
from cipher import decrypt, schedule, KEY
OUT = "out/"
Z = np.load(OUT+"ciphers.npz"); R = json.load(open(OUT+"security.json"))
L512 = schedule(KEY, (512, 512, 3))
save = savefig

# encryption / decryption grid
fig, axs = plt.subplots(3, 4, figsize=(W2, 5.6))
for j, n in enumerate(NAMES):
    P = load(f"{n}_512"); C = Z[f"{n}_512_C"]; D = decrypt(C, sched=L512)
    for i, (I, t) in enumerate(((P, "Plain"), (C, "Cipher"), (D, "Decrypted"))):
        axs[i, j].imshow(I); axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
        axs[i, j].set_title(f"({'abcdefghijkl'[i*4+j]}) {n}, {t.lower()}", fontsize=8.5)
fig.tight_layout(h_pad=0.6, w_pad=0.3); save(fig, "fig_enc_grid")

# histograms
fig, axs = plt.subplots(2, 4, figsize=(W2, 3.4), sharex=True)
for j, n in enumerate(NAMES):
    P = load(f"{n}_512"); C = Z[f"{n}_512_C"]
    for i, I in enumerate((P, C)):
        a = axs[i, j]
        for ch in range(3):
            h = np.bincount(I[..., ch].ravel(), minlength=256)
            a.fill_between(np.arange(256), h, step="mid", color=RGBC[ch], alpha=0.25 if i == 0 else 0.0, lw=0)
            a.step(np.arange(256), h, where="mid", color=RGBC[ch], lw=0.5 if i == 0 else 0.4, label="RGB"[ch])
        if i == 1: a.set_ylim(800, 1300)
        a.set_xlim(0, 255); a.tick_params(labelsize=7)
        a.set_title(f"({'abcdefgh'[i*4+j]}) {n}, {'plain' if i == 0 else 'cipher'}", fontsize=8.5)
        if i == 1: a.set_xlabel("Pixel value")
    if j == 0: axs[0, 0].legend(frameon=False, fontsize=7); axs[0, 0].set_ylabel("Count"); axs[1, 0].set_ylabel("Count")
fig.tight_layout(h_pad=0.6); save(fig, "fig_hist")

# correlation scatter (Peppers 512), all three channels
P = load("Peppers_512"); C = Z["Peppers_512_C"]; rr = np.random.default_rng(5)
fig, axs = plt.subplots(2, 3, figsize=(W2, 4.6))
dirs = [("horizontal", (0, 1)), ("vertical", (1, 0)), ("diagonal", (1, 1))]
for r, (I, lab) in enumerate(((P, "Plain"), (C, "Cipher"))):
    for k, (dn, (dy, dx)) in enumerate(dirs):
        ax = axs[r, k]; ys = rr.integers(0, 511, 3000); xs = rr.integers(0, 511, 3000)
        for ch in range(3):
            g = I[..., ch].astype(float)
            ax.scatter(g[ys, xs], g[ys+dy, xs+dx], s=1.0, color=RGBC[ch], alpha=0.45, lw=0, rasterized=True, label="RGB"[ch])
        cc = [R["Peppers_512"]["plain" if r == 0 else "cipher"]["corr"][ch]["HVD"[k]] for ch in range(3)]
        ax.text(6, 248, "\n".join(f"$r_{{{'RGB'[c]}}}$ = {cc[c]:+.4f}" for c in range(3)), fontsize=6.5, va="top",
                bbox=dict(fc="w", ec="0.7", lw=0.5, boxstyle="round,pad=0.25", alpha=0.9))
        ax.set_xlim(0, 255); ax.set_ylim(0, 255); ax.set_aspect("equal")
        ax.set_title(f"({'abcdef'[r*3+k]}) {lab}, {dn}", fontsize=8.5)
        ax.set_xlabel(r"$P(i,j)$"); ax.set_ylabel("Adjacent pixel" if k == 0 else "")
fig.tight_layout(); save(fig, "fig_corr")

# key sensitivity: images (top) and every one of the 256 key bits (bottom)
C2 = np.load(OUT+"ks_C2.npy"); D2 = np.load(OUT+"ks_D2.npy")
diff = np.abs(C.astype(int) - C2.astype(int)).astype(np.uint8)
fig = plt.figure(figsize=(W2, 3.9)); gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.78])
for k, (I, t) in enumerate(((C, "(a) $C$ with key $K$"), (C2, "(b) $C'$, key bit 0 flipped"), (diff, "(c) $|C-C'|$"), (D2, "(d) $C$ decrypted with $K'$"))):
    a = fig.add_subplot(gs[0, k]); a.imshow(I); a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=8)
kb = R["key_bits_all"]; b = np.arange(256)
a1 = fig.add_subplot(gs[1, :2]); a1.plot(b, kb["npcr"], ".", ms=2.2, color="#0072B2"); a1.axhline(99.6094, color="k", lw=0.6, ls="--")
a1.set_xlim(-2, 257); a1.set_xlabel("Flipped key bit"); a1.set_ylabel("NPCR (%)"); a1.set_ylim(99.45, 99.75)
a1.set_title("(e) NPCR between $C$ and $C'$ for each key bit", fontsize=8); a1.tick_params(labelsize=7)
a2 = fig.add_subplot(gs[1, 2:]); a2.plot(b, 100*np.array(kb["bits"]), ".", ms=2.2, color="#D55E00"); a2.axhline(50, color="k", lw=0.6, ls="--")
a2.set_xlim(-2, 257); a2.set_xlabel("Flipped key bit"); a2.set_ylabel("Changed bits (%)"); a2.set_ylim(49.5, 50.5)
a2.set_title("(f) Share of changed cipher bits for each key bit", fontsize=8); a2.tick_params(labelsize=7)
fig.tight_layout(h_pad=0.8, w_pad=0.4); save(fig, "fig_keysens")

# special images
fig, axs = plt.subplots(2, 3, figsize=(W2, 3.9))
for r, nm in enumerate(("black", "white")):
    I = np.zeros((512, 512, 3), np.uint8) if nm == "black" else np.full((512, 512, 3), 255, np.uint8)
    Cs = np.load(OUT+f"special_{nm}.npy")
    axs[r, 0].imshow(I); axs[r, 0].add_patch(plt.Rectangle((0, 0), 511, 511, fill=False, ec="0.5", lw=0.6))
    axs[r, 1].imshow(Cs)
    for ch in range(3):
        h = np.bincount(Cs[..., ch].ravel(), minlength=256); axs[r, 2].step(np.arange(256), h, where="mid", color=RGBC[ch], lw=0.4, label="RGB"[ch])
    axs[r, 2].set_xlim(0, 255); axs[r, 2].set_ylim(800, 1300); axs[r, 2].set_xlabel("Pixel value"); axs[r, 2].tick_params(labelsize=7)
    for a in axs[r, :2]: a.set_xticks([]); a.set_yticks([])
    lab = "abcdef"
    axs[r, 0].set_title(f"({lab[r*3]}) All-{nm} plain", fontsize=8.5); axs[r, 1].set_title(f"({lab[r*3+1]}) Cipher", fontsize=8.5)
    axs[r, 2].set_title(f"({lab[r*3+2]}) Cipher histogram", fontsize=8.5)
axs[0, 2].legend(frameon=False, fontsize=7, ncol=3)
fig.tight_layout(); save(fig, "fig_special")
print("figures done")
