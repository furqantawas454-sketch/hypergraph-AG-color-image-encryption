# Step 1: offline training of the public activation sigma of the message network
import numpy as np, json, time
from activation import *
t0 = time.time()
best, hist = train(generations=300, pop=64, elite=8, immigrants=4, seed=2026,
                   log=lambda g, s, th: print(g, s, th, f"{time.time()-t0:.0f}s", flush=True))
rng = np.random.default_rng(7)
untrained = [report(table(random_theta(rng))) for _ in range(200)]   # untrained = random valid parameters
q = lambda v: (v * (2 * v + 1)) & 255
hand = rotl(q(rotl(q(X), 4)), 2).astype(np.uint8)                    # hand-designed quadratic activation
# random byte permutations as a reference for what a "generic" bijection achieves
randp = [report(np.random.default_rng(100 + i).permutation(256).astype(np.uint8)) for i in range(100)]
R = {"theta": [int(v) for v in best], "history": hist, "trained": report(table(best)),
     "untrained_mean": {k: float(np.mean([u[k] for u in untrained])) for k in untrained[0]},
     "untrained_best_DU": int(min(u["DU_xor"] for u in untrained)),
     "hand_quadratic": report(hand), "random_perm_mean": {k: float(np.mean([u[k] for u in randp])) for k in randp[0]}, "seconds": time.time() - t0}
json.dump(R, open("out/activation.json", "w"), indent=1)
print(json.dumps({k: R[k] for k in ("theta", "trained", "untrained_mean", "hand_quadratic")}, indent=1))
