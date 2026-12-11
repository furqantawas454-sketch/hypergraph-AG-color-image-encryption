# Step 3: layer-by-layer diffusion of a one-value change, Theorem 1 check and ablations
import numpy as np, json
from common import *
from cipher import *
R = {}; rr = np.random.default_rng(11)

def trial_curve(sched, x0, nlayers):
    """Changed-pixel fraction after each layer for one random +1 change at a random point/channel."""
    N = x0.shape[0]; j = rr.integers(0, N); c = rr.integers(0, 3)
    x1 = x0.copy(); x1[j, c] = (x1[j, c] + 1) & 255
    a, b = x0.copy(), x1.copy(); out = []; masks = []
    for L in sched["layers"][:nlayers]:
        a = layer_forward(a, L); b = layer_forward(b, L)
        d = a != b; out.append((float(d.any(1).mean()), float(d.mean()), int(d.any(1).sum())))
        masks.append(d.any(1))
    return out, masks

def run(sched, P, trials, nlayers=4):
    x0 = P.reshape(-1, 3).astype(np.int64)[sched["perm"]]
    res = [trial_curve(sched, x0, nlayers)[0] for _ in range(trials)]
    arr = np.array(res)                                    # trials x layers x 3
    return {"pix_mean": arr[:, :, 0].mean(0).tolist(), "pix_min": arr[:, :, 0].min(0).tolist(),
            "byte_mean": arr[:, :, 1].mean(0).tolist(), "count_min": arr[:, :, 2].min(0).astype(int).tolist(),
            "trials": trials}

for size, trials in ((256, 300), (512, 60)):
    P = load(f"Peppers_{size}"); S = schedule(KEY, P.shape); q = S["q"]
    r = run(S, P, trials)
    r["bound_count"] = (q - 2) ** 2; r["bound_frac"] = (q - 2) ** 2 / q ** 2
    r["theorem_holds"] = bool(r["count_min"][1] >= (q - 2) ** 2)
    R[f"proposed_{size}"] = r; print(size, r["pix_mean"], r["count_min"], r["bound_count"], flush=True)

# ablations on 256 x 256
P = load("Peppers_256"); S = schedule(KEY, P.shape); q = 256; N = q * q
cls = [L["cls"] for L in S["layers"]]
R["abl_same_class"] = run(schedule(KEY, P.shape, classes=[cls[0]] * 4), P, 100)
rg = np.random.default_rng(5)
rand_groups = [np.argsort(rg.random(N)) // q for _ in range(4)]             # random partition into q blocks of size q
R["abl_random_hypergraph"] = run(schedule(KEY, P.shape, groups_override=rand_groups), P, 100)
R["abl_two_classes_alternating"] = run(schedule(KEY, P.shape, classes=[cls[0], cls[1], cls[0], cls[1]]), P, 100)
for k in ("abl_same_class", "abl_random_hypergraph", "abl_two_classes_alternating"): print(k, R[k]["pix_mean"], flush=True)

# spatial masks for the figure (one change, point space), proposed and random hypergraph
x0 = P.reshape(-1, 3).astype(np.int64)[S["perm"]]
rr = np.random.default_rng(4); _, m1 = trial_curve(S, x0, 3)
rr = np.random.default_rng(4); _, m2 = trial_curve(schedule(KEY, P.shape, groups_override=rand_groups), x0, 3)
np.savez_compressed("out/diffusion_masks.npz", plane=np.array(m1), random=np.array(m2))
json.dump(R, open("out/diffusion.json", "w"), indent=1)
