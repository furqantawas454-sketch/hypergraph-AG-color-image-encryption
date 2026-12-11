# Step 5: noise and cropping applied to the Peppers cipher image (updates security.json)
import numpy as np, json
from skimage.metrics import structural_similarity as ssim
from common import *
from cipher import encrypt, decrypt, schedule, KEY
OUT = "out/"; R = json.load(open(OUT+"security.json"))
P = load("Peppers_512"); L = schedule(KEY, P.shape); C = encrypt(P, sched=L)
def psnr(a, b):
    m = np.mean((a.astype(float)-b.astype(float))**2); return float(10*np.log10(255**2/m)) if m > 0 else float("inf")
rob = {}; outs = {}; rr = np.random.default_rng(3)
def record(k, Cn):
    D = decrypt(Cn, sched=L); rob[k] = {"psnr": psnr(P, D), "ssim": float(ssim(P, D, channel_axis=2)), "changed_bytes": float(np.mean(Cn != C)*100)}
    outs[k] = D; outs[k+"_cipher"] = Cn
Cn = C.copy(); Cn[200, 300, 1] ^= 1; record("one_bit", Cn)
for dens in (0.001, 0.01, 0.05):
    Cn = C.copy(); m = rr.random(C.shape[:2]) < dens
    Cn[m] = np.where(rr.random((int(m.sum()), 1)) < 0.5, 0, 255); record(f"sp_{dens}", Cn)
for var in (0.0001, 0.001):
    Cn = np.round(np.clip(C/255 + rr.normal(0, np.sqrt(var), C.shape), 0, 1)*255).astype(np.uint8); record(f"gauss_{var}", Cn)
for nm, sl in (("crop_1_16", (slice(0,128), slice(0,128))), ("crop_1_4", (slice(128,384), slice(128,384)))):
    Cn = C.copy(); Cn[sl] = 0; record(nm, Cn)
R["robustness"] = rob; json.dump(R, open(OUT+"security.json", "w"), indent=1)
np.savez_compressed(OUT+"robust_outputs.npz", **outs); print(json.dumps(rob))
