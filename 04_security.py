# Step 4: security and performance analysis of the hypergraph cipher
import numpy as np, json, time, os, platform, subprocess
from scipy.stats import norm, chi2
from common import *
from cipher import encrypt, decrypt, schedule, KEY, NONCE
OUT = "out/"; os.makedirs(OUT, exist_ok=True)
R = {}

def critical(MN, F=255):
    out = {}
    for al in (0.05, 0.01, 0.001):
        n = (F - norm.ppf(1-al)*np.sqrt(F/MN)) / (F+1) * 100   # Wu et al. (2011): one-sided lower critical value
        mu = (F+2)/(3*F+3)*100
        sg = np.sqrt((F+2)*(F*F+2*F+3)/(18*(F+1)**2*MN*F))*100
        q = norm.ppf(al/2)
        out[str(al)] = {"N": n, "U_lo": mu+q*sg, "U_hi": mu-q*sg}
    return out
R["npcr_uaci_critical"] = {"256": critical(256*256), "512": critical(512*512)}

def local_entropy(ch, k=30, TB=1936, seed=0):
    """Mean Shannon entropy of k randomly chosen non-overlapping blocks of TB pixels (raster-order blocks)."""
    rng = np.random.default_rng(seed); v = ch.ravel(); nb = v.size // TB
    idx = rng.choice(nb, size=k, replace=False)
    return float(np.mean([entropy(v[i*TB:(i+1)*TB]) for i in idx]))

rng = np.random.default_rng(12345)
mc = [np.mean([entropy(rng.integers(0,256,1936,dtype=np.uint8)) for _ in range(30)]) for _ in range(3000)]
R["local_entropy_mc"] = {"mean": float(np.mean(mc)), "lo_0.05": float(np.percentile(mc,2.5)), "hi_0.05": float(np.percentile(mc,97.5)),
                         "lo_0.001": float(np.percentile(mc,0.05)), "hi_0.001": float(np.percentile(mc,99.95))}
R["chi2_crit_0.05"] = float(chi2.ppf(0.95, 255)); R["chi2_crit_0.01"] = float(chi2.ppf(0.99, 255))

cache = {}; SCH = {}
for size in (256, 512):
    SCH[size] = L = schedule(KEY, (size, size, 3))
    for n in NAMES:
        P = load(f"{n}_{size}"); C = encrypt(P, sched=L); D = decrypt(C, sched=L)
        assert (D == P).all()
        cache[(n, size)] = (P, C)
        r = {"lossless": True}
        for tag, I in (("plain", P), ("cipher", C)):
            r[tag] = {"entropy": [entropy(I[...,c]) for c in range(3)],
                      "local_entropy": [local_entropy(I[...,c], seed=c) for c in range(3)],
                      "chi2": [chisq(I[...,c]) for c in range(3)],
                      "corr": [corr_all(I[...,c]) for c in range(3)],
                      "cross_channel": {"RG": float(np.corrcoef(I[...,0].ravel(), I[...,1].ravel())[0,1]),
                                        "RB": float(np.corrcoef(I[...,0].ravel(), I[...,2].ravel())[0,1]),
                                        "GB": float(np.corrcoef(I[...,1].ravel(), I[...,2].ravel())[0,1])}}
        # differential attack: change one random colour value by +1 (mod 256), 100 trials
        rr = np.random.default_rng(7); NP=[]; UA=[]; per_ch=[]; BD=[]
        for t in range(100):
            P2 = P.copy(); i, j, c = rr.integers(0,size), rr.integers(0,size), rr.integers(0,3)
            P2[i,j,c] = (int(P2[i,j,c]) + 1) % 256
            C2 = encrypt(P2, sched=L)
            a, b = npcr_uaci(C, C2); NP.append(a); UA.append(b); BD.append(bit_diff(C, C2))
            per_ch.append([npcr_uaci(C[...,k], C2[...,k])[0] for k in range(3)])
        r["npcr"] = {"mean": float(np.mean(NP)), "min": float(np.min(NP)), "max": float(np.max(NP))}
        r["uaci"] = {"mean": float(np.mean(UA)), "min": float(np.min(UA)), "max": float(np.max(UA))}
        r["bitdiff"] = {"mean": float(np.mean(BD)), "min": float(np.min(BD))}
        r["npcr_per_channel"] = np.mean(per_ch, axis=0).tolist()
        R[f"{n}_{size}"] = r
        print(n, size, "done", flush=True)

# key sensitivity (Peppers 512): flip one bit of the 256-bit key at several positions
P, C = cache[("Peppers", 512)]
ks = {}
for b in (0, 37, 64, 101, 128, 165, 200, 255):
    K2 = bytearray(KEY); K2[b // 8] ^= 1 << (b % 8); K2 = bytes(K2)
    C2 = encrypt(P, K2); D2 = decrypt(C, K2)
    e = npcr_uaci(C, C2); d = npcr_uaci(P, D2)
    ks[str(b)] = {"enc_npcr": e[0], "enc_uaci": e[1], "enc_bits": bit_diff(C, C2), "dec_npcr": d[0], "dec_uaci": d[1],
                  "dec_entropy": float(np.mean([entropy(D2[...,c]) for c in range(3)]))}
    if b == 0: np.save(OUT+"ks_C2.npy", C2); np.save(OUT+"ks_D2.npy", D2)
R["key_sensitivity"] = ks
# every one of the 256 key bits (Peppers 256): NPCR and changed-bit rate of the cipher images
P256 = load("Peppers_256"); C256 = encrypt(P256); allb = []
for b in range(256):
    K2 = bytearray(KEY); K2[b // 8] ^= 1 << (b % 8); C2 = encrypt(P256, bytes(K2))
    allb.append((npcr_uaci(C256, C2)[0], npcr_uaci(C256, C2)[1], bit_diff(C256, C2)))
allb = np.array(allb); R["key_bits_all"] = {"npcr": allb[:, 0].tolist(), "uaci": allb[:, 1].tolist(), "bits": allb[:, 2].tolist()}
# nonce: flipping one bit of the public nonce, and encrypting the same image twice with fresh nonces
nb = []
for b in range(0, 128, 8):
    N2 = bytearray(NONCE); N2[b // 8] ^= 1 << (b % 8); C2 = encrypt(P256, nonce=bytes(N2))
    nb.append(npcr_uaci(C256, C2) + (bit_diff(C256, C2),))
nb = np.array(nb); R["nonce_sensitivity"] = {"npcr_mean": float(nb[:, 0].mean()), "npcr_min": float(nb[:, 0].min()),
                                             "uaci_mean": float(nb[:, 1].mean()), "bits_mean": float(nb[:, 2].mean())}
# key sensitivity over 100 random keys and random bit positions (Peppers 256)
P256 = load("Peppers_256"); rr = np.random.default_rng(99); kb = []
for t in range(100):
    K1 = bytes(rr.integers(0, 256, 32, dtype=np.uint8)); b = int(rr.integers(0, 256))
    K2 = bytearray(K1); K2[b // 8] ^= 1 << (b % 8)
    kb.append(npcr_uaci(encrypt(P256, K1), encrypt(P256, bytes(K2))) + (0,))
kb = np.array(kb)[:, :2]; R["key_sensitivity_random"] = {"npcr_mean": float(kb[:,0].mean()), "npcr_min": float(kb[:,0].min()), "uaci_mean": float(kb[:,1].mean())}
R["key_space"] = {"bits": 256}

# special images
sp = {}
for nm, I in (("black", np.zeros((512,512,3), np.uint8)), ("white", np.full((512,512,3), 255, np.uint8))):
    Cs = encrypt(I, sched=SCH[512]); assert (decrypt(Cs, sched=SCH[512]) == I).all()
    sp[nm] = {"entropy": [entropy(Cs[...,c]) for c in range(3)], "chi2": [chisq(Cs[...,c]) for c in range(3)],
              "corr": [corr_all(Cs[...,c]) for c in range(3)]}
    np.save(OUT+f"special_{nm}.npy", Cs)
B1 = np.zeros((512,512,3), np.uint8); B2 = B1.copy(); B2[0,0,0] = 1
sp["black_1px_npcr_uaci"] = npcr_uaci(encrypt(B1, sched=SCH[512]), encrypt(B2, sched=SCH[512]))
R["special"] = sp

# speed: key schedule (once per key and image size) and encryption/decryption with a stored schedule
spd = {}
for nm, I in (("256x256", load("Peppers_256")), ("512x512", load("Peppers_512")), ("768x512", load("Kodim23_768x512")), ("1024x1024", load("Kodim23_1024"))):
    Ts=[]; Td=[]; Tk=[]
    for _ in range(3):
        t0=time.perf_counter(); L = schedule(KEY, I.shape); Tk.append(time.perf_counter()-t0)
    encrypt(I, sched=L)
    for _ in range(5):
        t0=time.perf_counter(); Cx = encrypt(I, sched=L); t1=time.perf_counter(); decrypt(Cx, sched=L); t2=time.perf_counter()
        Ts.append(t1-t0); Td.append(t2-t1)
    spd[nm] = {"sched_s": float(np.mean(Tk)), "enc_s": float(np.mean(Ts)), "dec_s": float(np.mean(Td)),
               "MBps": float(I.size/np.mean(Ts)/2**20), "total_s": float(np.mean(Tk)+np.mean(Ts))}
cpu = subprocess.run("lscpu | grep 'Model name'", shell=True, capture_output=True, text=True).stdout.strip()
R["speed"] = spd; R["platform"] = {"cpu": cpu, "python": platform.python_version(), "numpy": np.__version__}
json.dump(R, open(OUT+"security.json","w"), indent=1)
np.savez_compressed(OUT+"ciphers.npz", **{f"{n}_{s}_C": cache[(n,s)][1] for (n,s) in cache})
print("ALL DONE")
