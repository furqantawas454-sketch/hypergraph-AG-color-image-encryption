# Step 10: writes every LaTeX table and the numbers used in the text from the saved JSON results (to paper/)
import json, os, numpy as np
OUT = "paper/tables/"; os.makedirs(OUT, exist_ok=True)
S = json.load(open("out/security.json"))
from scipy.stats import norm
for sz in ("256", "512"):   # NPCR critical value of Wu et al. (one-sided, lower)
    for al in ("0.05", "0.01", "0.001"):
        S["npcr_uaci_critical"][sz][al]["N"] = (255 - norm.ppf(1-float(al))*np.sqrt(255/int(sz)**2))/256*100
DF = json.load(open("out/diffusion.json")); AT = json.load(open("out/attacks.json")); AC = json.load(open("out/activation.json"))
NAMES = ["Peppers", "Baboon", "Airplane", "Fruits"]; SIZES = (256, 512)
def f(x, d=4): return f"{x:.{d}f}".replace("-", "$-$") if x < 0 else f"{x:.{d}f}"
def table(name, caption, label, colspec, header, rows, note=None, size="footnotesize"):
    s = ["\\begin{table}[!htbp]", "\\centering", f"\\{size}", f"\\caption{{{caption}}}\\label{{{label}}}",
         f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header, "\\midrule"]
    for r in rows: s.append(r if r.startswith("\\midrule") else r + " \\\\")
    s += ["\\bottomrule", "\\end{tabular}"]
    if note: s.append(f"\\par\\vspace{{2pt}}\\parbox{{0.95\\linewidth}}{{\\scriptsize {note}}}")
    s.append("\\end{table}"); open(OUT + name + ".tex", "w").write("\n".join(s) + "\n")

# ---------------- network analysis
tr, un, hd, rp = AC["trained"], AC["untrained_mean"], AC["hand_quadratic"], AC["random_perm_mean"]
def g(d, k, fmt): return fmt.format(d[k])
rows = [f"Differential uniformity (XOR) & {un['DU_xor']:.1f} & {hd['DU_xor']} & \\textbf{{{tr['DU_xor']}}} & {rp['DU_xor']:.1f} & 4",
        f"Differential uniformity (addition mod 256) & {un['DU_add']:.1f} & {hd['DU_add']} & \\textbf{{{tr['DU_add']}}} & {rp['DU_add']:.1f} & --",
        f"Nonlinearity NL & {un['NL']:.1f} & {hd['NL']} & \\textbf{{{tr['NL']}}} & {rp['NL']:.1f} & 112",
        f"Max. differential probability DP & {un['DP']:.4f} & {hd['DP']:.4f} & \\textbf{{{tr['DP']:.4f}}} & {rp['DP']:.4f} & 0.0156",
        f"Max. linear probability LP & {un['LP']:.4f} & {hd['LP']:.4f} & \\textbf{{{tr['LP']:.4f}}} & {rp['LP']:.4f} & 0.0156",
        f"SAC (mean) & {un['SAC_mean']:.4f} & {hd['SAC_mean']:.4f} & \\textbf{{{tr['SAC_mean']:.4f}}} & {rp['SAC_mean']:.4f} & 0.5049",
        f"SAC (range) & {un['SAC_min']:.3f}--{un['SAC_max']:.3f} & {hd['SAC_min']:.3f}--{hd['SAC_max']:.3f} & \\textbf{{{tr['SAC_min']:.3f}--{tr['SAC_max']:.3f}}} & {rp['SAC_min']:.3f}--{rp['SAC_max']:.3f} & 0.453--0.563",
        f"BIC (min. nonlinearity of bit pairs) & {un['BIC_NL']:.1f} & {hd['BIC_NL']} & \\textbf{{{tr['BIC_NL']}}} & {rp['BIC_NL']:.1f} & 112",
        f"Fixed points & {un['fixed_points']:.2f} & {hd['fixed_points']} & \\textbf{{{tr['fixed_points']}}} & {rp['fixed_points']:.2f} & 0"]
table("t_activation", "Cryptographic quality of the activation $\\sigma$ before and after training. Lower is better for differential uniformity, DP, LP and fixed points, higher is better for NL and BIC, and SAC should be close to 0.5. Training brings $\\sigma$ from the weak level of an untrained member of the family to the level of a typical random byte permutation.",
      "tab:activation", "lrrrrr", "Measure & Untrained$^{a}$ & Hand-designed$^{b}$ & \\textbf{Trained} & Random perm.$^{c}$ & AES S-box \\\\", rows,
      note="$^{a}$Mean over 200 random parameter vectors $\\theta$ of the same family. $^{b}$$\\mathrm{rotl}_2(q(\\mathrm{rotl}_4(q(t))))$ with $q(t)=t(2t+1)$. $^{c}$Mean over 100 random permutations of $\\mathbb Z_{256}$. AES values from \\cite{daemen2002}; the AES S-box is an algebraic optimum and is shown only as a reference point.")
rows = [f"Parameters $\\theta$ & 15 (three cubic polynomials, three rotations)",
        f"Population, elite, random immigrants & 64, 8, 4",
        f"Generations & {len(AC['history'])}",
        f"Variation & uniform crossover; 1--3 coefficient mutations",
        f"Constraint & Rivest's conditions kept by projection after each mutation",
        f"Loss & $J(\\sigma)=\\delta_\\oplus+\\delta_++\\max|W|/8$",
        f"Training time & {AC['seconds']/60:.1f} min (one CPU core)"]
table("t_training", "Settings of the evolutionary training of the activation. Training is done once, offline, and its result $\\theta^*$ is a public constant of the cipher.",
      "tab:training", "ll", "Item & Value \\\\", rows)
rows = []
for sz in ("256", "512"):
    r = DF[f"proposed_{sz}"]; q = int(sz)
    rows.append(f"AG$(2,{q})$ & {r['trials']} & " + " & ".join(f"{100*v:.4f}" for v in r["pix_mean"]) + f" & {r['count_min'][1]:,} & {r['bound_count']:,}".replace(",", "\\,"))
table("t_diffusion", "Share of changed pixels (\\%) after each layer when one colour value of Peppers is increased by one, averaged over random positions, together with the smallest number of changed pixels seen after layer 2 and the lower bound $(q-2)^2$ of Theorem~\\ref{thm:diff}.",
      "tab:diffusion", "lrrrrrrr", "Plane & Trials & Layer 1 & Layer 2 & Layer 3 & Layer 4 & min. after layer 2 & bound $(q-2)^2$ \\\\", rows,
      note="After layer 1 exactly the $q$ pixels of one line change, as predicted. After layer 2 every pixel changed in every trial, which is above the bound; the bound allows for the worst case in which two pixels per line cancel.")
ab = [("Proposed (four distinct slopes)", DF["proposed_256"]), ("Same slope in every layer", DF["abl_same_class"]),
      ("Two slopes, alternating", DF["abl_two_classes_alternating"]), ("Random hypergraph, same edge size", DF["abl_random_hypergraph"])]
rows = [f"{n} & " + " & ".join(f"{100*v:.2f}" for v in d["pix_mean"]) for n, d in ab]
table("t_ablation", "Ablation of the hypergraph ($256\\times256$, Peppers): share of changed pixels (\\%) after each layer for a one-value change. The plane structure, not just the size of the hyperedges, gives full diffusion in two layers; repeating a slope gives no diffusion beyond one line.",
      "tab:ablation", "lrrrr", "Hypergraph & Layer 1 & Layer 2 & Layer 3 & Layer 4 \\\\", rows)
d = AT["diff_16"]; rows = []
for r in range(4):
    rows.append(f"{r+1} & {d['chi2_mean'][r]:.1f} & {d['chi2_max'][r]:.1f} & {100*d['frac_reject_1pct'][r]:.2f} & {AT['linrel_full'][r]} & {AT['linrel_no_node_map'][r]}")
rb = AT["diff_random_baseline"]
rows += ["\\midrule", f"Random data & {rb['chi2_mean']:.1f} & -- & {100*rb['frac_reject_1pct']:.2f} & 0 & --"]
table("t_attack", f"Attacks on reduced versions of the cipher. Left: chosen-plaintext differential test on a $16\\times16$ image (one plane AG$(2,16)$, {d['M']:,} pairs with a $+1$ difference in one value); $\\chi^2$ of the output-difference histogram of each of the 768 output bytes and the share of bytes that fail the test at the 1\\% level. Right: number of affine GF(2) relations between the plain and cipher bits of an $8\\times8$ image, found from {AT['linrel_setup']['M']:,} random plain images.".replace(",", "\\,"),
      "tab:attack", "crrrcc", "Layers & $\\chi^2$ mean & $\\chi^2$ max & rejected (\\%) & relations, proposed & relations, no node map \\\\", rows,
      note=f"Critical value $\\chi^2_{{0.01}}(255)={d['crit_1pct']:.2f}$. The 24 relations after one layer without the node map are the parities of the 8 lines in each of the 3 channels; the 3 that remain are the parities of whole channels, which every conservative layer keeps. The node map removes all of them.")

# ---------------- histograms / entropy
chi = S["chi2_crit_0.05"]; chi1 = S["chi2_crit_0.01"]
def mark(v): return f"{v:.2f}" + ("$^{\\ddagger}$" if v > chi1 else "$^{\\dagger}$" if v > chi else "")
rows = []
for s in SIZES:
    for n in NAMES: rows.append(f"{n} & {s} & " + " & ".join(mark(v) for v in S[f"{n}_{s}"]["cipher"]["chi2"]))
for nm in ("black", "white"): rows.append(f"All-{nm} & 512 & " + " & ".join(mark(v) for v in S["special"][nm]["chi2"]))
table("t_chi2", "Chi-square statistics of the cipher-image histograms for each colour channel. A value below the critical value means that the histogram cannot be told apart from a uniform one; the plain images give values in the tens of thousands.",
      "tab:chi2", "lcrrr", "Image & Size & R & G & B \\\\", rows,
      note=f"Critical values: $\\chi^2_{{0.05}}(255)={chi:.2f}$, $\\chi^2_{{0.01}}(255)={chi1:.2f}$. $^{{\\dagger}}$ Above the 5\\% value but below the 1\\% value. $^{{\\ddagger}}$ Above the 1\\% value. With 30 channel tests, about 1.5 values above the 5\\% value and 0.3 above the 1\\% value are expected even for a perfect random source. The compared works show their histograms as figures, so no numeric comparison is given.")
rows = []
for s in SIZES:
    for n in NAMES:
        e = S[f"{n}_{s}"]["cipher"]["entropy"]; rows.append(f"{n} & {s} & " + " & ".join(f"{v:.4f}" for v in e) + f" & {np.mean(e):.4f}")
rows += ["\\midrule",
 "Peppers, Zhou et al. \\cite{zhou2025} & 512 & 7.9993 & 7.9994 & 7.9992 & 7.9993",
 "Pepper, Yao et al. \\cite{yao2023hopfield}$^{a}$ & 512 & 7.9993 & 7.9992 & 7.9992 & 7.99923",
 "Peppers, Stoycheva et al. \\cite{stoycheva2025}$^{a}$ & 512 & -- & -- & -- & 7.9993",
 "Airplane, Subathra and Thanikaiselvan \\cite{subathra2025}$^{a}$ & -- & -- & -- & -- & 7.9971",
 "BoatsColor, Zou et al. \\cite{zou2025memristor}$^{a}$ & $780\\times576$ & -- & -- & -- & 7.9999",
 "Airfield (grey), Liu et al. \\cite{liu2022fdhnn}$^{a}$ & 512 & -- & -- & -- & 7.9992",
 "Almola et al. \\cite{almola2026}$^{a}$ & -- & -- & -- & -- & 7.9991",
 "Panwar et al. \\cite{panwar2024} (avg.) & 256 & -- & -- & -- & 7.9992",
 "Tao et al. \\cite{tao2025} (avg.) & -- & -- & -- & -- & 7.9994",
 "Wang et al. \\cite{wang2026} (avg.) & -- & -- & -- & -- & 7.9982"]
table("t_entropy", "Information entropy of each colour channel of the cipher images, compared with values reported for recent neural-network-based and chaos-based schemes. The ideal value is 8 bits; for a truly random image of the same size the expected value is about 7.9972 ($256\\times256$) and 7.9993 ($512\\times512$), which all our values reach.",
      "tab:entropy", "lcrrrr", "Image & Size & R & G & B & Average \\\\", rows,
      note="$^{a}$Schemes that use a neural network (Hopfield network, memristive neurons, deep features or a trained network) to produce key material. Values are copied as printed in each paper.")
mc = S["local_entropy_mc"]; rows = []
for s in SIZES:
    for n in NAMES:
        e = S[f"{n}_{s}"]["cipher"]["local_entropy"]
        ok = sum(mc["lo_0.05"] <= v <= mc["hi_0.05"] for v in e); ok3 = all(mc["lo_0.001"] <= v <= mc["hi_0.001"] for v in e)
        rows.append(f"{n} & {s} & " + " & ".join(f"{v:.5f}" + ("" if mc["lo_0.05"] <= v <= mc["hi_0.05"] else "$^{\\dagger}$") for v in e) + f" & {ok}/3 & {'Yes' if ok3 else 'No'}")
table("t_localentropy", "Local Shannon entropy of each colour channel of the cipher images and the result of the randomness test of Wu et al.\\ \\cite{wu2013local} at the 5\\% level. Local entropy is computed on small random blocks, so it detects local patterns that the global entropy can miss.",
      "tab:localentropy", "lcrrrcc", "Image & Size & R & G & B & Pass ($\\alpha$=0.05) & Pass ($\\alpha$=0.001) \\\\", rows,
      note=f"$k=30$ blocks of $T_B=1936$ pixels; acceptance intervals: [{mc['lo_0.05']:.5f}, {mc['hi_0.05']:.5f}] for $\\alpha=0.05$ and [{mc['lo_0.001']:.5f}, {mc['hi_0.001']:.5f}] for $\\alpha=0.001$, from 3000 Monte-Carlo trials on truly random blocks. $^{{\\dagger}}$Outside the 5\\% interval; with 24 channel tests about 1.2 such values are expected for a perfect random source. To our knowledge, the compared colour-image works in Table~\\ref{{tab:entropy}} do not report local entropy, so no external comparison is possible.")

# ---------------- correlation
rows = []
for n in NAMES:
    for tag in ("plain", "cipher"):
        c = S[f"{n}_512"][tag]["corr"]
        rows.append(f"{n if tag == 'plain' else ''} & {tag} & " + " & ".join("/".join(f(c[ch][d], 4) for ch in range(3)) for d in "HVD"))
table("t_corr", "Correlation coefficients of adjacent pixels in the horizontal (H), vertical (V) and diagonal (D) directions for the R/G/B channels of the $512\\times512$ images, before and after encryption.",
      "tab:corr", "lllll", "Image & & H (R/G/B) & V (R/G/B) & D (R/G/B) \\\\", rows, size="scriptsize")
c = S["Peppers_512"]["cipher"]["corr"]
rows = ["Zhou et al. \\cite{zhou2025} (Peppers, R/G/B, 512) & 0.0010/$-$0.0001/$-$0.0012 & $-$0.0013/$-$0.0009/0.0007 & 0.0020/0.0012/$-$0.0008",
        "Subathra and Thanikaiselvan \\cite{subathra2025}$^{a}$ (Airplane) & $-$0.0021456 & $-$0.0029691 & $-$0.0045902",
        "Liu et al. \\cite{liu2022fdhnn}$^{a}$ (Airfield, grey, 512) & $-$0.0007 & $-$0.0060 & 0.0077",
        "Stoycheva et al. \\cite{stoycheva2025}$^{a}$ (Peppers, 512) & \\multicolumn{3}{c}{$-$0.0002 (one value)}",
        "Alexan et al. \\cite{alexan2025} (Peppers, 256) & $-$0.00329 & 0.00031 & $-$0.00567",
        "Panwar et al. \\cite{panwar2024} (avg., 256) & 0.0020 & 0.0004 & 0.0013",
        "\\textbf{Proposed} (Peppers, R/G/B, 512) & " + " & ".join("/".join(f(c[ch][d], 4) for ch in range(3)) for d in "HVD")]
table("t_corrcmp", "Adjacent-pixel correlation of the cipher images compared with values reported for other schemes. All values are at the level expected from sampling noise for a random image of this size (about $\\pm0.004$).",
      "tab:corrcmp", "llll", "Scheme & H & V & D \\\\", rows, size="scriptsize",
      note="$^{a}$Neural-network-based schemes. Values are copied as printed in each paper.")
rows = []
for n in NAMES:
    p = S[f"{n}_512"]["plain"]["cross_channel"]; q = S[f"{n}_512"]["cipher"]["cross_channel"]
    rows.append(f"{n} & " + " & ".join(f"{p[k]:.4f}" for k in ("RG", "RB", "GB")) + " & " + " & ".join(f(q[k], 5) for k in ("RG", "RB", "GB")))
table("t_cross", "Correlation between the R, G and B channels at the same pixel positions, before and after encryption ($512\\times512$). Because the network treats the three channels as one set of nodes with edges between them, the strong inter-channel correlation of the plain images is removed.",
      "tab:cross", "lrrrrrr", "Image & \\multicolumn{3}{c}{Plain} & \\multicolumn{3}{c}{Cipher} \\\\\n & R--G & R--B & G--B & R--G & R--B & G--B \\\\", rows,
      note="Most compared works encrypt or report the channels separately and do not give cross-channel values.")

# ---------------- differential attack
cr = S["npcr_uaci_critical"]; rows = []
for s in SIZES:
    c5 = cr[str(s)]["0.05"]
    for n in NAMES:
        r = S[f"{n}_{s}"]; ok = r["npcr"]["mean"] > c5["N"] and c5["U_lo"] <= r["uaci"]["mean"] <= c5["U_hi"]
        rows.append(f"{n} & {s} & {r['npcr']['mean']:.4f} & {r['npcr']['min']:.4f} & {r['uaci']['mean']:.4f} & {r['uaci']['min']:.2f}--{r['uaci']['max']:.2f} & {r['bitdiff']['mean']*100:.2f} & {'Yes' if ok else 'No'}")
c256 = cr["256"]["0.05"]; c512 = cr["512"]["0.05"]
table("t_npcr", "NPCR and UACI (\\%) over 100 random one-value changes per image, the share of changed cipher bits, and the result of the statistical test of Wu et al.\\ \\cite{wu2011npcr} at the 5\\% level.",
      "tab:npcr", "lcrrrccc", "Image & Size & NPCR mean & NPCR min & UACI mean & UACI range & bits (\\%) & Pass \\\\", rows,
      note=f"Critical values ($\\alpha=0.05$): $256\\times256$: $\\mathcal{{N}}^*={c256['N']:.4f}$, $\\mathcal{{U}}^*\\in[{c256['U_lo']:.4f},{c256['U_hi']:.4f}]$; $512\\times512$: $\\mathcal{{N}}^*={c512['N']:.4f}$, $\\mathcal{{U}}^*\\in[{c512['U_lo']:.4f},{c512['U_hi']:.4f}]$. Pass: mean NPCR above $\\mathcal{{N}}^*$ and mean UACI inside the interval.")
rows = ["Zhou et al. \\cite{zhou2025} & Peppers (512) & 99.6202 & 33.4739",
        "Stoycheva et al. \\cite{stoycheva2025}$^{a}$ & Peppers (512) & 99.8631 & 33.5565",
        "Zou et al. \\cite{zou2025memristor}$^{a}$ & BoatsColor ($780\\times576$) & 99.6042 & 33.4895",
        "Liu et al. \\cite{liu2022fdhnn}$^{a}$ & Airfield, grey (512) & 99.6048 & 33.4054",
        "Subathra and Thanikaiselvan \\cite{subathra2025}$^{a}$ & -- & 99.9 & 33.46",
        "Almola et al. \\cite{almola2026}$^{a}$ & -- & 99.66 & 33.9069",
        "Alexan et al. \\cite{alexan2025} & Peppers (256) & 99.6068 & 32.0919",
        "Tao et al. \\cite{tao2025} & average & 99.6172 & 33.4646",
        "{\\.I}nce et al. \\cite{ince2024} & 14 colour images, avg. & 99.6122 & 33.4690"]
for n, s in (("Peppers", 512), ("Baboon", 512), ("Airplane", 512), ("Peppers", 256)):
    r = S[f"{n}_{s}"]; rows.append(f"\\textbf{{Proposed}} & {n} ({s}) & \\textbf{{{r['npcr']['mean']:.4f}}} & \\textbf{{{r['uaci']['mean']:.4f}}}")
table("t_npcrcmp", "NPCR and UACI of the proposed scheme compared with values reported for recent neural-network-based and chaos-based schemes. The ideal values for a $512\\times512$ image are 99.6094\\% and 33.4635\\%; values far above them, such as an NPCR of 99.9\\%, are not better but indicate a bias \\cite{wu2011npcr}.",
      "tab:npcrcmp", "llrr", "Scheme & Image (size) & NPCR (\\%) & UACI (\\%) \\\\", rows,
      note="$^{a}$Neural-network-based schemes. Values are copied as printed in each paper.")

# ---------------- key
ks = S["key_sensitivity"]; rows = []
for b, r in ks.items():
    rows.append(f"{b} & {r['enc_npcr']:.4f} & {r['enc_uaci']:.4f} & {r['enc_bits']*100:.2f} & {r['dec_npcr']:.4f} & {r['dec_uaci']:.4f}")
kr = S["key_sensitivity_random"]
kb = S["key_bits_all"]; nn = S["nonce_sensitivity"]
rows += ["\\midrule", f"all 256 bits (Peppers 256), mean & {np.mean(kb['npcr']):.4f} & {np.mean(kb['uaci']):.4f} & {100*np.mean(kb['bits']):.2f} & -- & --",
         f"all 256 bits (Peppers 256), worst & {min(kb['npcr']):.4f} & {min(kb['uaci']):.4f} & {100*min(kb['bits']):.2f} & -- & --",
         f"100 random keys, random bit & {kr['npcr_mean']:.4f} & {kr['uaci_mean']:.4f} & -- & -- & --",
         f"one nonce bit (16 positions) & {nn['npcr_mean']:.4f} & {nn['uaci_mean']:.4f} & {100*nn['bits_mean']:.2f} & -- & --",
         "\\midrule", "Zhou et al. \\cite{zhou2025} (one-bit change) & -- & -- & -- & 99.60--99.61 & 31.6--34.05"]
table("t_keysens", "Key sensitivity when one bit of the 256-bit key (or of the public nonce) is flipped: difference between the two cipher images, and difference between the plain image and its decryption with the wrong key. The first eight rows are for Peppers ($512\\times512$).",
      "tab:keysens", "lrrrrr", "Flipped key bit & \\multicolumn{3}{c}{Encryption ($C$ vs $C'$)} & \\multicolumn{2}{c}{Wrong-key decryption} \\\\\n & NPCR (\\%) & UACI (\\%) & bits (\\%) & NPCR (\\%) & UACI (\\%) \\\\", rows,
      note="For decryption the reference is the plain image, so UACI depends on the image content and is not expected to equal 33.46\\%. Values of Zhou et al.\\ are from their key sensitivity table.")
rows = ["Zou et al. \\cite{zou2025memristor}$^{a}$ & $10^{128}\\approx2^{425}$",
        "Liu et al. \\cite{liu2022fdhnn}$^{a}$ & $10^{150}\\approx2^{498}$",
        "Zhou et al. \\cite{zhou2025tdadl}$^{a}$ & $2^{208}$",
        "Almola et al. \\cite{almola2026}$^{a}$ & $2^{256}$ (AES key)",
        "Subathra and Thanikaiselvan \\cite{subathra2025}$^{a}$ & $2^{674}$",
        "Stoycheva et al. \\cite{stoycheva2025}$^{a}$ & $10^{736}\\approx2^{2446}$",
        "Panwar et al. \\cite{panwar2024} & $2^{128}$", "Tao et al. \\cite{tao2025} & $2^{192}$", "Zhou et al. \\cite{zhou2025} & $2^{256}$",
        "Wang et al. \\cite{wang2026} & $2^{384}$",
        "\\textbf{Proposed} & $\\mathbf{2^{256}}$ (exact bits, no floating point)"]
table("t_keyspace", "Key space of the proposed scheme compared with recent neural-network-based and chaos-based image ciphers. A key space above $2^{128}$ is enough to resist brute-force search; larger reported values mostly count floating-point parameters at full precision.",
      "tab:keyspace", "ll", "Scheme & Key space \\\\", rows,
      note="$^{a}$Neural-network-based schemes. Values are copied as printed in each paper. In the proposed scheme every one of the $2^{256}$ keys gives a different embedding, set of slopes and weights, because the key passes through SHAKE-256, and there are no weak parameter regions as in chaotic maps.")

# ---------------- chosen plaintext
eq = AT["equivalent_keystream"]; rows = []
for n in NAMES:
    e = eq[n]; rows.append(f"{n} & {e['add_npcr']:.4f} & {e['xor_npcr']:.4f}")
li = AT["linearity"]
table("t_cpa", "Chosen-plaintext tests ($512\\times512$). An attacker encrypts the all-zero image and tries to use $C_0=E(\\mathbf 0)$ as an equivalent keystream. For an additive or XOR keystream cipher, $E(P)-C_0$ or $E(P)\\oplus C_0$ would equal $P$; here both differ from $P$ in about 99.6\\% of the values.",
      "tab:cpa", "lrr", "Image & $E(P)-C_0$ vs $P$, NPCR (\\%) & $E(P)\\oplus C_0$ vs $P$, NPCR (\\%) \\\\", rows,
      note=f"Linearity test with $P_1$ = Peppers and $P_2$ = Baboon: $E(P_1\\oplus P_2)$ differs from $E(P_1)\\oplus E(P_2)\\oplus C_0$ in {li['xor_npcr']:.4f}\\% of the values, and $E(P_1+P_2)$ from $E(P_1)+E(P_2)-C_0$ in {li['add_npcr']:.4f}\\%. All tests use one fixed nonce, which is the attacker's best case.")

rows = []
for nm in ("black", "white"):
    sp = S["special"][nm]
    rows.append(f"All-{nm} & " + "/".join(f"{v:.4f}" for v in sp["entropy"]) + " & " + " & ".join("/".join(f(sp["corr"][ch][d], 4) for ch in range(3)) for d in "HVD"))
table("t_special", "Entropy and adjacent-pixel correlation of the cipher images of the all-black and all-white plain images ($512\\times512$). Such images defeat ciphers whose diffusion depends on pixel values being non-zero; here they give the same noise-like cipher images as natural images.",
      "tab:special", "lllll", "Image & Entropy (R/G/B) & Corr. H (R/G/B) & Corr. V (R/G/B) & Corr. D (R/G/B) \\\\", rows, size="scriptsize",
      note=f"Two all-black images that differ in one bit of one value give cipher images with NPCR {S['special']['black_1px_npcr_uaci'][0]:.4f}\\% and UACI {S['special']['black_1px_npcr_uaci'][1]:.4f}\\%. Liu et al.\\ \\cite{{liu2022fdhnn}} report entropy 7.9975 for their all-black and all-white $256\\times256$ grey cipher images.")

# ---------------- speed
sp = S["speed"]; rows = []
for nm in ("256x256", "512x512", "768x512", "1024x1024"):
    r = sp[nm]; rows.append(f"${nm.replace('x', '\\times')}\\times3$ & {r['sched_s']:.4f} & {r['enc_s']:.4f} & {r['dec_s']:.4f} & {r['MBps']:.2f}")
table("t_speed", f"Running time of the proposed scheme in seconds (mean of 3 key schedules and 5 encryptions and decryptions; {S['platform']['cpu'].split(':')[-1].strip()}, Python {S['platform']['python']}, NumPy {S['platform']['numpy']}, one thread). The key schedule depends only on the key and the image size, so it is computed once and reused for every image of that size.",
      "tab:speed", "lrrrr", "Image size & Key schedule & Encryption & Decryption & Throughput (MB/s) \\\\", rows)
rows = ["Liu et al. \\cite{liu2022fdhnn}$^{a}$ & grey images & 0.0806 & 0.3395 & 1.3284",
        "Zhou et al. \\cite{zhou2025} & MATLAB, R9-7940HX & 0.7711 & 3.0342 & --",
        "Alexan et al. \\cite{alexan2025} & Mathematica, Core i7 & 0.1602 & 0.4851 & --",
        f"\\textbf{{Proposed}} (encryption) & Python/NumPy, one core & \\textbf{{{sp['256x256']['enc_s']:.4f}}} & \\textbf{{{sp['512x512']['enc_s']:.4f}}} & \\textbf{{{sp['1024x1024']['enc_s']:.4f}}}",
        f"\\textbf{{Proposed}} (with key schedule) & Python/NumPy, one core & {sp['256x256']['total_s']:.4f} & {sp['512x512']['total_s']:.4f} & {sp['1024x1024']['total_s']:.4f}"]
table("t_speedcmp", "Encryption time in seconds compared with schemes that report times for the same image sizes.",
      "tab:speedcmp", "llrrr", "Scheme & Platform & $256\\times256$ & $512\\times512$ & $1024\\times1024$ \\\\", rows,
      note="Times come from different software and hardware and are only a rough guide. $^{a}$Grey images (one third of the data of a colour image); the 512 value is for the Hill image.")
rob = S["robustness"]; rows = []
for k, lab in (("one_bit", "One flipped bit"), ("sp_0.001", "Salt \\& pepper 0.1\\%"), ("sp_0.01", "Salt \\& pepper 1\\%"), ("sp_0.05", "Salt \\& pepper 5\\%"),
               ("gauss_0.0001", "Gaussian $\\sigma^2=10^{-4}$"), ("gauss_0.001", "Gaussian $\\sigma^2=10^{-3}$"), ("crop_1_16", "Cropping 1/16"), ("crop_1_4", "Cropping 1/4")):
    r = rob[k]; rows.append(f"{lab} & {r['changed_bytes']:.4f} & {r['psnr']:.2f} & {r['ssim']:.4f}")
table("t_robust", "Quality of the Peppers image ($512\\times512$) decrypted from a damaged cipher image. Any damage, even one flipped bit, spreads over the whole decrypted image. This is the price of full diffusion in both directions and is discussed in Section~\\ref{sec:discussion}.",
      "tab:robust", "lrrr", "Damage & changed cipher bytes (\\%) & PSNR (dB) & SSIM \\\\", rows)

# ---------------- numbers used in the text
avg = lambda k, sub: np.mean([S[f"{n}_{s}"][k][sub] for n in NAMES for s in SIZES])
N = {"AvgEntVal": f"{np.mean([np.mean(S[f'{n}_512']['cipher']['entropy']) for n in NAMES]):.4f}",
     "MaxCorrVal": f"{max(abs(v) for n in NAMES for s in SIZES for ch in range(3) for v in S[f'{n}_{s}']['cipher']['corr'][ch].values()):.4f}",
     "AvgNPCRVal": f"{avg('npcr', 'mean'):.4f}", "AvgUACIVal": f"{avg('uaci', 'mean'):.4f}",
     "MinNPCRVal": f"{min(S[f'{n}_{s}']['npcr']['min'] for n in NAMES for s in SIZES):.4f}",
     "EncTwoVal": f"{sp['256x256']['enc_s']:.3f}", "EncFiveVal": f"{sp['512x512']['enc_s']:.3f}", "EncTenVal": f"{sp['1024x1024']['enc_s']:.3f}", "SchedFiveVal": f"{sp['512x512']['sched_s']:.3f}",
     "DUTrVal": str(tr["DU_xor"]), "DUUnVal": f"{un['DU_xor']:.1f}", "NLTrVal": str(tr["NL"]), "NLUnVal": f"{un['NL']:.1f}",
     "KeyRandNPCRVal": f"{kr['npcr_mean']:.4f}", "KeyRandMinVal": f"{kr['npcr_min']:.4f}",
     "KeyBitsMinVal": f"{min(S['key_bits_all']['npcr']):.4f}",
     "LinXorVal": f"{li['xor_npcr']:.4f}", "LinAddVal": f"{li['add_npcr']:.4f}",
     "TrainMinVal": f"{AC['seconds']/60:.1f}"}
open("paper/numbers.tex", "w").write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in N.items()) + "\n")
print(N)
