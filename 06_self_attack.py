# Step 6: attacks on reduced versions of the cipher
#  (a) chosen-plaintext differential distinguisher on a 16 x 16 image (one plane AG(2,16))
#  (b) search for linear (GF(2)) relations between plain and cipher bits on an 8 x 8 image (AG(2,8))
#  (c) equivalent-keystream and linearity tests on 512 x 512 images
import numpy as np, json
from scipy.stats import chi2 as chi2d
from common import *
from cipher import *
R = {}

# ---------- (a) differential distinguisher ----------
def diff_test(sched, M, rng, nl):
    N = sched["layers"][0]["g"].size; pos = 0                     # input difference: +1 on point 0, channel R
    H = np.zeros((nl, N * 3, 256), np.int32); idx = np.arange(N * 3)
    for _ in range(M):
        a = rng.integers(0, 256, (N, 3)).astype(np.int64); b = a.copy(); b[pos, 0] = (b[pos, 0] + 1) & 255
        for r, L in enumerate(sched["layers"][:nl]):
            a = layer_forward(a, L); b = layer_forward(b, L)
            H[r, idx, ((b - a) & 255).ravel()] += 1
    e = M / 256.0; c2 = ((H - e) ** 2 / e).sum(2)                   # chi-square per output byte, per depth
    crit = chi2d.ppf(0.99, 255)
    return {"chi2_mean": c2.mean(1).tolist(), "chi2_max": c2.max(1).tolist(),
            "frac_reject_1pct": (c2 > crit).mean(1).tolist(), "zero_diff_frac": (H[:, :, 0] / M).mean(1).tolist(),
            "M": M, "crit_1pct": float(crit), "hist_example": H[:, 100].tolist()}

rng = np.random.default_rng(31)
S16 = schedule(KEY, (16, 16, 3), n_line=4)
R["diff_16"] = diff_test(S16, 16384, rng, 4)
print("diff", np.round(R["diff_16"]["chi2_mean"], 1), R["diff_16"]["frac_reject_1pct"], flush=True)
# baseline: a truly random function gives chi2 ~ 255 and ~1% rejections
H0 = rng.integers(0, 256, (768, 16384)); hh = np.stack([np.bincount(h, minlength=256) for h in H0])
c2 = ((hh - 64.0) ** 2 / 64.0).sum(1); R["diff_random_baseline"] = {"chi2_mean": float(c2.mean()), "frac_reject_1pct": float((c2 > chi2d.ppf(0.99, 255)).mean())}

# ---------- (b) linear relations over GF(2) ----------
def gf2_rank(rows):
    """Rank of a 0/1 matrix (rows x cols) with packed 64-bit words and row reduction."""
    A = np.packbits(rows.astype(np.uint8), axis=1, bitorder="little")
    pad = (-A.shape[1]) % 8; A = np.pad(A, ((0, 0), (0, pad))).view(np.uint64).copy()
    nrow, ncol = rows.shape; r = 0
    for c in range(ncol):
        w, b = divmod(c, 64); bit = np.uint64(1) << np.uint64(b)
        col = (A[r:, w] & bit) != 0
        if not col.any(): continue
        p = r + int(np.argmax(col)); A[[r, p]] = A[[p, r]]
        hit = (A[:, w] & bit) != 0; hit[r] = False
        A[hit] ^= A[r]; r += 1
        if r == nrow: break
    return r

def linear_relations(sched, M, rng, nl):
    N = sched["layers"][0]["g"].size; out = []
    P = rng.integers(0, 256, (M, N, 3)).astype(np.int64)
    C = P.copy(); bits = lambda X: np.unpackbits(X.reshape(M, -1).astype(np.uint8), axis=1)
    pb = bits(P)
    for r, L in enumerate(sched["layers"][:nl]):
        C = np.stack([layer_forward(c, L) for c in C])
        rows = np.concatenate([np.ones((M, 1), np.uint8), pb, bits(C)], 1)
        out.append(rows.shape[1] - gf2_rank(rows))                 # number of independent affine relations
    return out

rng = np.random.default_rng(41); M = 4096
S8 = schedule(KEY, (8, 8, 3), n_line=4)
R["linrel_full"] = linear_relations(S8, M, rng, 4)
R["linrel_no_node_map"] = linear_relations(schedule(KEY, (8, 8, 3), n_line=4, node_map=False), M, rng, 4)
R["linrel_setup"] = {"M": M, "plain_bits": 64 * 24, "cipher_bits": 64 * 24}
print("linrel", R["linrel_full"], R["linrel_no_node_map"], flush=True)

# ---------- (c) equivalent keystream and linearity (512 x 512) ----------
S = schedule(KEY, (512, 512, 3)); E = lambda X: encrypt(X, sched=S)
C0 = E(np.zeros((512, 512, 3), np.uint8)); eq = {}
for n in NAMES:
    P = load(f"{n}_512"); C = E(P)
    eq[n] = {"add_npcr": npcr_uaci((C - C0), P)[0], "xor_npcr": npcr_uaci(C ^ C0, P)[0]}
R["equivalent_keystream"] = eq
P1 = load("Peppers_512"); P2 = load("Baboon_512")
R["linearity"] = {"xor_npcr": npcr_uaci(E(P1 ^ P2), E(P1) ^ E(P2) ^ C0)[0],
                  "add_npcr": npcr_uaci(E(P1 + P2), E(P1) + E(P2) - C0)[0]}
json.dump(R, open("out/attacks.json", "w"), indent=1)
print(json.dumps({k: R[k] for k in ("equivalent_keystream", "linearity")}))

# ---------- (d) differential probability of the message network, trained vs untrained activation ----------
from activation import table as act_table, random_theta
def mlp_dp(sigma, seed, n=1 << 20):
    """Largest empirical probability of an output difference of phi for input difference (1,0,0) (xor), 24-bit outputs."""
    S = schedule(bytes([seed]) * 32, (16, 16, 3), sigma=sigma); L = S["layers"][0]; r = np.random.default_rng(seed)
    e = r.integers(0, 256, (n, 3)).astype(np.int64); e2 = e.copy(); e2[:, 0] ^= 1
    k = L["k"][:1].repeat(n, 0); LL = dict(L); LL["k"] = k
    d = message(e, LL) ^ message(e2, LL); code = (d[:, 0] << 16) | (d[:, 1] << 8) | d[:, 2]
    return float(np.bincount(code, minlength=1 << 24).max() / n)
rng = np.random.default_rng(99); keys = range(1, 9)
R["mlp_dp_trained"] = [mlp_dp(None, s) for s in keys]
R["mlp_dp_untrained"] = [mlp_dp(act_table(random_theta(rng)), s) for s in keys]
print("mlp dp", np.mean(R["mlp_dp_trained"]), np.mean(R["mlp_dp_untrained"]), flush=True)
json.dump(R, open("out/attacks.json", "w"), indent=1)

# ---------- (e) one layer, bytes on the changed line only: trained vs untrained activation ----------
def one_layer(sigma, seed, M=16384):
    S1 = schedule(bytes([seed]) * 32, (16, 16, 3), sigma=sigma, n_line=1); L = S1["layers"][0]
    rr = np.random.default_rng(seed); on = np.where(L["g"] == L["g"][0])[0]; on = on[on != 0]
    H = np.zeros((len(on) * 3, 256), np.int64); idx = np.arange(len(on) * 3)
    for _ in range(M):
        a = rr.integers(0, 256, (256, 3)).astype(np.int64); b = a.copy(); b[0, 0] = (b[0, 0] + 1) & 255
        H[idx, ((layer_forward(b, L) - layer_forward(a, L)) & 255)[on].ravel()] += 1
    c2 = ((H - M / 256) ** 2 / (M / 256)).sum(1)
    return float(c2.mean()), float((c2 > chi2d.ppf(0.99, 255)).mean())
rng = np.random.default_rng(5)
R["one_layer_trained"] = [one_layer(None, s) for s in (1, 2, 3)]
R["one_layer_untrained"] = [one_layer(act_table(random_theta(rng)), s) for s in (1, 2, 3)]
json.dump(R, open("out/attacks.json", "w"), indent=1)
