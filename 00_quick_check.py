# Step 0: quick check - encrypt and decrypt Peppers (512 x 512) and print a few measures
import time, numpy as np
from common import load, entropy, corr_all, npcr_uaci
from cipher import encrypt, decrypt, schedule, KEY, NONCE
P = load("Peppers_512")
t0 = time.perf_counter(); S = schedule(KEY, P.shape, NONCE); t1 = time.perf_counter()
C = encrypt(P, sched=S); t2 = time.perf_counter(); D = decrypt(C, sched=S)
P2 = P.copy(); P2[100, 200, 1] ^= 1; C2 = encrypt(P2, sched=S)
print("Lossless decryption :", bool((D == P).all()))
print(f"Key schedule time   : {t1-t0:.4f} s")
print(f"Encryption time     : {t2-t1:.4f} s")
print(f"Cipher entropy      : {np.mean([entropy(C[..., c]) for c in range(3)]):.4f}")
for c, n in enumerate("RGB"): print(f"Corr. horizontal {n}  : {corr_all(C[..., c])['H']:+.4f}")
n, u = npcr_uaci(C, C2); print(f"NPCR / UACI (%)     : {n:.4f} / {u:.4f}")
