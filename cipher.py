# Colour image encryption with a conservative hypergraph neural network on a finite affine plane.
#
# Nodes   : the pixels of an H x W x 3 image; each node carries its RGB vector in Z_256^3.
# Graph   : the image is placed (by a secret keyed embedding) on t copies of the affine plane
#           AG(2, q), q = 2^k. In each layer the hyperedges are the q lines of one parallel class
#           (or, when t > 1, the "stacks" that join the same point in all t planes).
# Layer   : conservative hyperedge message passing. Each hyperedge sums its nodes with keyed odd
#           weights, every node except one keyed pivot adds a message computed from that sum by a
#           small integer MLP, and the pivot absorbs the weighted negative sum of the messages,
#           so the hyperedge sum is conserved and the layer can be undone. A keyed node map with
#           cross-channel mixing follows.
# Key     : 256-bit secret key + 128-bit public nonce, expanded with SHAKE-256.
import hashlib
import numpy as np
from activation import table as _sigma_table

# trained activation parameters (output of 01_train_activation.py)
SIGMA_THETA = (222, 207, 206, 16, 4, 19, 109, 4, 232, 4, 209, 203, 238, 120, 7)
SIGMA = _sigma_table(SIGMA_THETA)
SIGMA_INV = np.argsort(SIGMA).astype(np.uint8)

KEY = bytes.fromhex("8f3a5c71e2d94b06a1c7f28e5d3b9a4417e6c0d8b2a59f3e7c1d4a6b8e0f2935")
NONCE = bytes.fromhex("5e2b9c4d1a7f3e6c8b0d2a4f6e1c3b5a")
LAYERS_SQUARE = 4

# ---- finite field GF(2^k) ---------------------------------------------------
POLY = {2: 0b111, 3: 0b1011, 4: 0b10011, 5: 0b100101, 6: 0b1000011, 7: 0b10000011,
        8: 0x11B, 9: 0x211, 10: 0x409, 11: 0x805}

def gf_mul(m, a, k):
    """m * a in GF(2^k) for an integer m and an integer array a."""
    a = np.asarray(a, dtype=np.int64).copy(); r = np.zeros_like(a); p = POLY[k]
    for i in range(k):
        if (m >> i) & 1: r ^= a
        a <<= 1; a = np.where(a >> k, a ^ p, a)
    return r

def plane_shape(H, W):
    """(q, t): t copies of AG(2, q) hold the H*W pixels."""
    if H == W and H >= 4 and (H & (H - 1)) == 0 and H.bit_length() - 1 in POLY:
        return H, 1
    if (H * W) % 65536 == 0:
        return 256, (H * W) // 65536
    raise ValueError("image size must be a square power of two, or a multiple of 256 x 256 pixels")

def class_groups(cls, q, t):
    """Hyperedge (group) id of every point for parallel class cls (0..q-1: slope, q: vertical, -1: stack)."""
    k = q.bit_length() - 1; N = t * q * q; j = np.arange(N)
    tau, a, b = j // (q * q), (j % (q * q)) // q, j % q
    if cls == -1: return (j % (q * q)).astype(np.int64)
    c = a if cls == q else b ^ gf_mul(cls, a, k)
    return (tau * q + c).astype(np.int64)

# ---- Z_256 helpers -----------------------------------------------------------
INV8 = np.zeros(256, np.int64); INV8[1::2] = [pow(int(v), -1, 256) for v in range(1, 256, 2)]

def det3(M):
    M = [[int(v) for v in r] for r in M]
    return (M[0][0]*(M[1][1]*M[2][2]-M[1][2]*M[2][1]) - M[0][1]*(M[1][0]*M[2][2]-M[1][2]*M[2][0])
            + M[0][2]*(M[1][0]*M[2][1]-M[1][1]*M[2][0]))

def inv3(M):
    M = np.asarray(M, dtype=np.int64); d = det3(M) % 256
    adj = np.array([[M[1,1]*M[2,2]-M[1,2]*M[2,1], M[0,2]*M[2,1]-M[0,1]*M[2,2], M[0,1]*M[1,2]-M[0,2]*M[1,1]],
                    [M[1,2]*M[2,0]-M[1,0]*M[2,2], M[0,0]*M[2,2]-M[0,2]*M[2,0], M[0,2]*M[1,0]-M[0,0]*M[1,2]],
                    [M[1,0]*M[2,1]-M[1,1]*M[2,0], M[0,1]*M[2,0]-M[0,0]*M[2,1], M[0,0]*M[1,1]-M[0,1]*M[1,0]]])
    return (adj * INV8[d]) % 256

def matmul8(V, M):
    """Row vectors V (n x 3) times M^T, mod 256."""
    return (V.astype(np.int64) @ np.asarray(M, np.int64).T) & 255

# ---- key schedule ----------------------------------------------------------------
class XOF:
    def __init__(self, key, nonce, tag): self.base = key + nonce + tag.encode()
    def __call__(self, label, n): return np.frombuffer(hashlib.shake_256(self.base + label.encode()).digest(n), np.uint8)

def _matrix(xof, label):
    """First 3x3 byte matrix with odd determinant from a keyed stream."""
    s = xof(label, 9 * 64).reshape(64, 3, 3)
    for M in s:
        if det3(M) % 2 == 1: return M.astype(np.int64)
    raise RuntimeError("no invertible matrix")

def layer_classes(q, t, xof, n_line):
    """n_line distinct parallel classes (slopes) chosen by the key, plus stack layers when t > 1."""
    r = xof("classes", 8 * (q + 1)).view(np.uint64)
    order = np.argsort(r, kind="stable")[:n_line]          # keyed choice of distinct classes from 0..q
    cl = [int(c) for c in order]
    if t == 1: return cl
    return [cl[0], -1, cl[1], -1] + cl[2:]                 # stacks spread a change across the t planes

def schedule(key=KEY, shape=(256, 256, 3), nonce=NONCE, n_line=LAYERS_SQUARE, classes=None, sigma=None,
             node_map=True, embed=True, groups_override=None):
    """Expand (key, nonce) into the secret embedding and the parameters of every layer.
    The keyword arguments after nonce are only used by the ablation studies."""
    H, W = shape[:2]; q, t = plane_shape(H, W); N = H * W
    xof = XOF(key, nonce, f"HGNN-AG|{H}|{W}|{q}|{t}|")
    perm = np.argsort(xof("embed", 8 * N).view(np.uint64), kind="stable") if embed else np.arange(N)
    cls = classes if classes is not None else layer_classes(q, t, xof, n_line)
    S = SIGMA if sigma is None else sigma
    layers = []
    for l, c in enumerate(cls):
        lab = f"layer{l}."
        g = class_groups(c, q, t) if groups_override is None else groups_override[l]
        w = (xof(lab + "w", 3 * N).reshape(N, 3).astype(np.int64)) | 1
        rank = xof(lab + "pivot", 4 * N).view(np.uint32)
        o = np.lexsort((rank, g)); first = np.ones(N, bool); first[1:] = g[o][1:] != g[o][:-1]
        piv = o[first]                                       # one keyed pivot per hyperedge
        layers.append({
            "cls": c, "g": g, "ng": int(g.max()) + 1, "w": w, "winv": INV8[w], "piv": piv,
            "k": xof(lab + "k", 3 * N).reshape(N, 3).astype(np.int64),         # node codes
            "A1": _matrix(xof, lab + "A1"), "b1": xof(lab + "b1", 3).astype(np.int64),
            "A2": _matrix(xof, lab + "A2"), "b2": xof(lab + "b2", 3).astype(np.int64),
            "A3": _matrix(xof, lab + "A3"),
            "M": _matrix(xof, lab + "M"), "s": xof(lab + "s", 3 * N).reshape(N, 3).astype(np.int64),
            "sigma": S, "node_map": node_map})
        L = layers[-1]; L["Minv"] = inv3(L["M"]); L["sigma_inv"] = np.argsort(S)
    return {"perm": perm, "layers": layers, "q": q, "t": t, "shape": (H, W, 3)}

# ---- the network -----------------------------------------------------------------
def hyperedge_sum(x, L):
    """e_L = sum of w_p x_p over each hyperedge, per channel, mod 256 (node -> hyperedge)."""
    wx = (L["w"] * x) & 255
    return np.stack([np.bincount(L["g"], weights=wx[:, c], minlength=L["ng"]) for c in range(3)], 1).astype(np.int64) & 255

def message(e_node, L):
    """Message MLP phi_p(e) = A3 sigma(A2 sigma(A1 (e xor k_p) + b1) + b2), applied row-wise (hyperedge -> node)."""
    S = L["sigma"]
    h = S[(matmul8(e_node ^ L["k"], L["A1"]) + L["b1"]) & 255].astype(np.int64)
    h = S[(matmul8(h, L["A2"]) + L["b2"]) & 255].astype(np.int64)
    return matmul8(h, L["A3"])

def messages(x, L):
    """Messages of all nodes, with the pivot correction that conserves every hyperedge sum."""
    e = hyperedge_sum(x, L); m = message(e[L["g"]], L)
    piv = L["piv"]; m[piv] = 0
    Ssum = np.stack([np.bincount(L["g"], weights=((L["w"] * m) & 255)[:, c], minlength=L["ng"]) for c in range(3)], 1).astype(np.int64) & 255
    m[piv] = (-L["winv"][piv] * Ssum[L["g"][piv]]) & 255
    return m

def layer_forward(x, L):
    x = (x + messages(x, L)) & 255
    if L["node_map"]:
        x = matmul8(L["sigma"][x ^ L["s"]].astype(np.int64), L["M"])
    return x

def layer_backward(x, L):
    if L["node_map"]:
        x = L["sigma_inv"][matmul8(x, L["Minv"])].astype(np.int64) ^ L["s"]
    return (x - messages(x, L)) & 255

def encrypt(P, key=KEY, nonce=NONCE, sched=None, upto=None):
    sched = sched or schedule(key, P.shape, nonce); perm = sched["perm"]
    x = P.reshape(-1, 3).astype(np.int64)[perm]          # secret embedding: point j holds pixel perm[j]
    for L in sched["layers"][:upto]: x = layer_forward(x, L)
    out = np.empty_like(x); out[perm] = x                # back to pixel positions
    return out.astype(np.uint8).reshape(P.shape)

def decrypt(C, key=KEY, nonce=NONCE, sched=None):
    sched = sched or schedule(key, C.shape, nonce); perm = sched["perm"]
    x = C.reshape(-1, 3).astype(np.int64)[perm]
    for L in reversed(sched["layers"]): x = layer_backward(x, L)
    out = np.empty_like(x); out[perm] = x
    return out.astype(np.uint8).reshape(C.shape)

def encrypt_points(x, sched, upto=None):
    """Run the layers on a point-ordered state (used by the diffusion analysis)."""
    for L in sched["layers"][:upto]: x = layer_forward(x, L)
    return x
