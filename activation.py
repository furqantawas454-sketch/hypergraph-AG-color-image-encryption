# Learnable activation of the message network: a family of byte permutations built from
# three cubic permutation polynomials modulo 256, each followed by a bit rotation, and the measures
# used to train it (differential uniformity, linearity, nonlinearity, SAC, BIC).
import numpy as np

X = np.arange(256, dtype=np.int64)

def rotl(v, r):
    v = np.asarray(v, dtype=np.int64)
    return ((v << r) | (v >> (8 - r))) & 255

def poly(v, c):
    """c0 + c1 t + c2 t^2 + c3 t^3 mod 256."""
    v = np.asarray(v, dtype=np.int64)
    return (c[0] + v * (c[1] + v * (c[2] + v * c[3]))) & 255

def is_perm_poly(c):
    # Rivest (2001): a1 odd, a2 (+a4..) even, a3 (+a5..) even
    return c[1] % 2 == 1 and c[2] % 2 == 0 and c[3] % 2 == 0

STAGES = 3
NPAR = 5 * STAGES

def table(theta):
    """theta = (c0,c1,c2,c3,r) per stage: sigma = rot_r3 o P3 o rot_r2 o P2 o rot_r1 o P1."""
    v = X
    for s in range(STAGES):
        c, r = theta[5 * s:5 * s + 4], theta[5 * s + 4]
        v = rotl(poly(v, c), r)
    return v.astype(np.uint8)

def fix(theta):
    """Project any integer vector onto the valid parameter set (Rivest's conditions, rotation 1..7)."""
    t = [int(v) & 255 for v in theta]
    for s in range(STAGES):
        t[5 * s + 1] |= 1; t[5 * s + 2] &= 254; t[5 * s + 3] &= 254; t[5 * s + 4] = 1 + (t[5 * s + 4] % 7)
    return tuple(t)

def random_theta(rng):
    return fix(rng.integers(0, 256, NPAR))

# ---- measures -------------------------------------------------------------
_A = np.arange(1, 256)
def ddt_max_xor(s):
    s = s.astype(np.int64); d = s[X[None, :] ^ _A[:, None]] ^ s[None, :]
    cnt = np.zeros((255, 256), np.int64); np.add.at(cnt, (np.repeat(np.arange(255), 256), d.ravel()), 1)
    return int(cnt.max()), cnt

def ddt_max_add(s):
    s = s.astype(np.int64); d = (s[(X[None, :] + _A[:, None]) & 255] - s[None, :]) & 255
    cnt = np.zeros((255, 256), np.int64); np.add.at(cnt, (np.repeat(np.arange(255), 256), d.ravel()), 1)
    return int(cnt.max())

_PAR = np.array([bin(i).count("1") & 1 for i in range(256)], np.int64)
def walsh(s):
    """W[a,b] = sum_x (-1)^(a.x xor b.s(x)) for all a,b (256 x 256)."""
    s = s.astype(np.int64)
    ax = _PAR[X[:, None] & X[None, :]]          # a.x  [a, x]
    bs = _PAR[X[:, None] & s[None, :]]          # b.s(x) [b, x]
    A = 1 - 2 * ax; B = 1 - 2 * bs
    return A @ B.T                              # [a, b]

def nonlinearity(s):
    W = walsh(s); return int(128 - np.abs(W[:, 1:]).max() // 2)

def lp_max(s):
    """Maximum linear probability ((W/256)^2) over nonzero output masks."""
    W = walsh(s); return float((np.abs(W[1:, 1:]).max() / 256.0) ** 2)

def dp_max(s):
    return ddt_max_xor(s)[0] / 256.0

def sac(s):
    """Strict avalanche matrix: P[output bit j flips | input bit i flipped]."""
    s = s.astype(np.int64); M = np.zeros((8, 8))
    for i in range(8):
        d = s ^ s[X ^ (1 << i)]
        M[i] = [((d >> j) & 1).mean() for j in range(8)]
    return M

def bic_nl(s):
    """Bit independence criterion: min nonlinearity of f_j xor f_k over output bit pairs."""
    s = s.astype(np.int64); best = 128
    for j in range(8):
        for k in range(j + 1, 8):
            f = ((s >> j) ^ (s >> k)) & 1
            F = 1 - 2 * f; A = 1 - 2 * _PAR[X[:, None] & X[None, :]]
            w = np.abs(A @ F).max(); best = min(best, int(128 - w // 2))
    return best

def objective(s):
    """Training loss: lower is better. Balances xor- and add-differential uniformity and linearity."""
    du_x = ddt_max_xor(s)[0]; du_a = ddt_max_add(s); W = walsh(s)
    lin = int(np.abs(W[1:, 1:]).max())
    return du_x + du_a + lin / 8.0, (du_x, du_a, int(128 - np.abs(W[:, 1:]).max() // 2))

def report(s):
    du_x, cnt = ddt_max_xor(s); M = sac(s)
    return {"DU_xor": du_x, "DU_add": ddt_max_add(s), "NL": nonlinearity(s), "DP": du_x / 256.0,
            "LP": lp_max(s), "SAC_mean": float(M.mean()), "SAC_min": float(M.min()), "SAC_max": float(M.max()),
            "BIC_NL": bic_nl(s), "fixed_points": int((s.astype(int) == X).sum())}

def train(generations=300, pop=64, elite=8, immigrants=4, seed=2026, log=None):
    """Evolutionary training of theta (gradient-free, since sigma is integer-valued):
    keep the elite, breed children by crossover and mutation, add a few random immigrants."""
    rng = np.random.default_rng(seed)
    P = [random_theta(rng) for _ in range(pop)]
    score = lambda th: objective(table(th))[0]
    S = [score(t) for t in P]; hist = []
    for g in range(generations):
        order = np.argsort(S, kind="stable"); P = [P[i] for i in order]; S = [S[i] for i in order]
        hist.append((g, float(S[0]), float(np.mean(S)), float(np.median(S))))
        if log and g % 20 == 0: log(g, S[0], P[0])
        kids = [random_theta(rng) for _ in range(immigrants)]
        while len(kids) < pop - elite:
            a = np.array(P[rng.integers(0, elite)]); b = np.array(P[rng.integers(0, pop // 2)])
            child = np.where(rng.random(NPAR) < 0.5, a, b)                     # uniform crossover
            for idx in rng.choice(NPAR, rng.integers(1, 4), replace=False):     # mutation
                child[idx] = rng.integers(0, 256) if rng.random() < 0.5 else child[idx] ^ (1 << rng.integers(0, 8))
            kids.append(fix(child))
        P = P[:elite] + kids; S = S[:elite] + [score(t) for t in kids]
    order = np.argsort(S, kind="stable")
    return P[order[0]], hist
