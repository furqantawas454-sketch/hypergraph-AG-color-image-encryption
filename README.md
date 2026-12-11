# Colour image encryption with a conservative hypergraph neural network on a finite affine plane

Code for the paper **"Colour Image Encryption with a Conservative Hypergraph Neural Network on a Finite Affine Plane"** (Furqan Ahmad).

The cipher is itself a hypergraph neural network:

- **Nodes:** the pixels of an H×W×3 image. Each node carries its RGB vector, so the three channels are encrypted together.
- **Hypergraph:** a q×q image (q = 2^k) has exactly as many pixels as the finite affine plane AG(2, q) has points. A secret keyed embedding places the pixels on the plane. In each layer the hyperedges are the q lines of one keyed parallel class (one slope). Images whose pixel count is a multiple of 256² use several copies of AG(2, 256) with extra "stack" layers.
- **Conservative hyperedge layer:** each line sums its nodes with odd keyed weights (`e_L = Σ w_p ⊙ x_p`). Every node except one keyed pivot adds a message `φ_p(e_L)`, and the pivot absorbs the weighted negative sum of the messages, so `e_L` is conserved and the layer can be undone exactly. A keyed node map `M·σ(x ⊕ s)` mixes the channels afterwards.
- **Message network:** a keyed integer MLP of width 3, `φ_p(e) = A3 σ(A2 σ(A1 (e ⊕ k_p) + b1) + b2)`, with matrices of odd determinant.
- **Trained activation:** `σ` is a composition of three cubic permutation polynomials mod 256 and bit rotations. Its 15 parameters are trained once, offline, by an evolutionary search (`01_train_activation.py`); the result is a public constant in `cipher.py`.
- **Key:** 256-bit secret key and 128-bit public nonce, expanded with SHAKE-256. Four layers for square images.
- **Diffusion bound:** two layers with different slopes carry a one-pixel change to at least (q−2)² pixels for every key (Theorem 1 of the paper).

Every figure and table in the paper can be reproduced with the scripts below. Run them in numbered order.

## Setup

You need Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

The code was tested with Python 3.13, NumPy 2.5, SciPy, Matplotlib 3.11, Pillow and scikit-image.

## Quick check (a few seconds)

```bash
python 00_quick_check.py
```

This encrypts and decrypts Peppers (512×512). Expected output (times depend on the machine):

```
Lossless decryption : True
Key schedule time   : 0.5058 s
Encryption time     : 0.3556 s
Cipher entropy      : 7.9993
Corr. horizontal R  : -0.0014
Corr. horizontal G  : -0.0017
Corr. horizontal B  : +0.0005
NPCR / UACI (%)     : 99.6071 / 33.4703
```

## Using the cipher

```python
from cipher import encrypt, decrypt, schedule
key = bytes(32)                         # your 256-bit secret key
nonce = bytes(16)                       # public 128-bit nonce; never reuse it with the same key
S = schedule(key, image.shape, nonce)   # once per key, nonce and image size
C = encrypt(image, sched=S)             # image: uint8 array of shape (H, W, 3)
P = decrypt(C, sched=S)
```

## Full reproduction

```bash
./run_all.sh
```

| Step | Script | What it does | Paper |
|---|---|---|---|
| – | `common.py` | Plot style, image loading and basic measures (entropy, correlation, chi-square, NPCR/UACI) | (module) |
| – | `activation.py` | Activation family, quality measures (DU, NL, DP, LP, SAC, BIC) and the evolutionary training | (module) |
| – | `cipher.py` | The cipher: GF(2^k) arithmetic, plane and parallel classes, key schedule (Algorithm 1), conservative layer, message network, encryption (Algorithm 2) and decryption (Algorithm 3) | (module) |
| 0 | `00_quick_check.py` | Encrypt/decrypt check on Peppers | – |
| 1 | `01_train_activation.py` | Offline training of the activation; untrained, hand-designed and random-permutation references | Fig. 6, Tables 1–2 |
| 2 | `02_schematics.py` | Explanatory figures: hypergraph, AG(2,4), conservative layer, message network, flowchart | Figs. 1–5 |
| 3 | `03_diffusion.py` | Changed pixels per layer, Theorem 1 check, ablation of the hypergraph | Fig. 7, Tables 3–4 |
| 4 | `04_security.py` | Encryption of all test images, histograms, correlation, entropy, local entropy, NPCR/UACI, key and nonce sensitivity (all 256 key bits), special images, speed | Tables 6–15, 17–19 |
| 5 | `05_robustness.py` | Bit flips, noise and cropping on the cipher image | Table 20 |
| 6 | `06_self_attack.py` | Differential distinguisher (16×16), GF(2) linear relations (8×8), equivalent keystream and linearity tests, trained vs untrained activation | Fig. 8, Tables 5, 16 |
| 7 | `07_figures.py` | Encryption grid, histograms, 2D correlation, key sensitivity, special images | Figs. 9–11, 13–14 |
| 8 | `08_analysis_figures.py` | Training, diffusion and self-attack figures | Figs. 6–8 |
| 9 | `09_scatter_3d.py` | 3D adjacent-pixel scatter plots | Fig. 12 |
| 10 | `10_tables.py` | Writes all LaTeX tables and numbers from the saved JSON results to `paper/` | all tables |

Steps 1, 3, 4 and 6 are the slow ones (a few minutes to about 15 minutes each on a laptop). Figures go to `figs/` (vector PDF and 600 dpi PNG), data to `out/`.

## Secret key and nonce

The fixed key and nonce in `cipher.py` (`KEY`, `NONCE`) are only for reproducing the paper. Use your own random key, and a fresh nonce for every image.

## Test images

`imgs/` holds the test images used in the paper (USC-SIPI and Kodak images, resized where needed).

## Note

AI assistance (Claude, Anthropic) was used to help write the code; the author reviewed it and takes responsibility for it.
