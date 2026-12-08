md(r'''
# AI4201 — Natural Object Recognition on CIFAR-10 with Custom CNNs and Transfer Learning

**Course:** AI4201 Machine Learning for Engineering · **Track A — Image Classification**
**Team:** Rawad Medhir · Mahmoud Salem · Hussain Munshi · Osama Albadi · Mohammed Alfaheid

This notebook is the single reproducible pipeline behind deliverables **D2–D6**. Every figure and table in the
technical report is produced here and written to `results/`.

| § | Content | Deliverable |
|---|---|---|
| 0 | Setup, seeds, software/hardware statement | D4 (reproducibility) |
| 1 | Problem definition | D1/D7 |
| 2 | Dataset card, integrity checks, EDA | D2 |
| 3 | Split, leakage and near-duplicate checks | D2 |
| 4 | Preprocessing and augmentation | D2 |
| 5 | Non-neural baselines (majority class, PCA + logistic regression) | D3 |
| 6 | Architectures, model summaries, diagrams | D4 |
| 7 | Training (4 experiments + 1 ablation) and learning curves | D4/D5 |
| 8 | Diagnosis and improvement study | D5 |
| 9 | Frozen-model test evaluation, comparison table, confidence intervals | D6 |
| 10 | Error analysis, Grad-CAM, calibration, selective prediction, robustness | D6 |
| 11 | Inference demo on unseen images | D8 |
| 12 | Engineering reflection and conclusions | D7 |

> **Execution modes.** With `RUN_TRAINING = False` (default) the notebook loads the checkpoints in `checkpoints/`
> and the per-epoch histories in `results/logs/` that were produced by the original training run
> (raw log preserved in `CIFAR10_Classifier_v1.ipynb` and `results/logs/original_training_log.txt`), then runs every
> evaluation step (≈ 15 min on CPU). With `RUN_TRAINING = True` all five models are retrained from scratch
> (≈ 5 h on the CPU listed below; minor numeric differences are expected because CPU kernels are not bit-exact).

> **Test-set policy.** The official 10,000-image test set is not used for any training, tuning, threshold or model-selection
> decision. All such decisions are taken on the 5,000-image validation split; the test set is touched only in §9–§11 after the
> design is frozen.
''')

md(r'''## 0. Setup and reproducibility''')
code(r'''
import os, json, time, random, platform, hashlib, csv, subprocess, warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from IPython.display import display, Markdown
import scipy
from scipy.stats import binomtest
import sklearn
from sklearn.metrics import (classification_report, confusion_matrix, f1_score, accuracy_score,
                             precision_recall_fscore_support)
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import torchvision.models as models

SEED = 42
RUN_TRAINING = False          # True -> retrain all models (~5 h on CPU)

DATA_DIR, CKPT_DIR = "./data", "checkpoints"
FIG_DIR, TAB_DIR, LOG_DIR = "results/figures", "results/tables", "results/logs"
for d in (DATA_DIR, CKPT_DIR, FIG_DIR, TAB_DIR, LOG_DIR):
    os.makedirs(d, exist_ok=True)

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def cpu_name():
    try:
        if platform.system() == "Windows":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True, timeout=20)
            return out.stdout.strip() or platform.processor()
        return platform.processor()
    except Exception:
        return platform.processor()

env = {
    "python": platform.python_version(), "os": f"{platform.system()} {platform.release()}",
    "torch": torch.__version__, "torchvision": torchvision.__version__, "numpy": np.__version__,
    "scikit-learn": sklearn.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
    "device": str(device), "cpu": cpu_name(), "logical_cpus": os.cpu_count(),
    "torch_threads": torch.get_num_threads(), "seed": SEED,
}
if torch.cuda.is_available():
    env["gpu"] = torch.cuda.get_device_name(0)
with open(os.path.join(LOG_DIR, "environment.json"), "w") as f:
    json.dump(env, f, indent=2)
for k, v in env.items():
    print(f"{k:>14}: {v}")

plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 200, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
PALETTE = {"baseline": "#9e9e9e", "main_no_aug": "#e07b39", "custom_improved": "#3b82c4",
           "resnet18_scratch": "#8e6cc0", "resnet18": "#2e9e5b"}

def savefig(name):
    plt.savefig(os.path.join(FIG_DIR, name), bbox_inches="tight")

def md_table(header, rows, floatfmt="{:.2f}"):
    fmt = lambda v: floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    s += "\n".join("| " + " | ".join(fmt(v) for v in r) + " |" for r in rows)
    display(Markdown(s))

def save_csv(name, header, rows):
    with open(os.path.join(TAB_DIR, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
''')

md(r'''
## 1. Problem definition

**Engineering decision supported.** A low-cost camera on a mechatronic platform (mobile robot, inspection or sorting cell,
UAV) delivers small, low-resolution crops of objects in its field of view. The perception module must assign each crop to
one of ten object categories so that the downstream planner can choose an action (e.g. *slow down for an animal*,
*keep distance from a vehicle*, *route a part*).

* **User:** the robot's planning/control software and the engineer who has to certify it.
* **Input / target:** an RGB image $x \in [0,1]^{3\times 32\times 32}$ → one class $t \in$ {plane, car, bird, cat, deer, dog, frog, horse, ship, truck}.
* **Constraints:** 32×32 input, CPU-only training and inference budget, no test-set tuning, and a requirement to know
  *when* the model is likely wrong (calibrated confidence) so that a safe fallback can be triggered.
* **Success metrics:** accuracy and macro-F1 on the held-out test set (balanced classes), the per-class confusion structure,
  calibration error, and CPU latency/size for deployability.
''')

md(r'''
## 2. Dataset card and exploratory analysis (D2)

| Field | Value |
|---|---|
| Name / version | CIFAR-10 (python version, `cifar-10-python.tar.gz`) |
| Source | A. Krizhevsky, University of Toronto — https://www.cs.toronto.edu/~kriz/cifar.html (downloaded automatically by `torchvision.datasets.CIFAR10`) |
| Size | 60,000 RGB images: 50,000 official train + 10,000 official test |
| Resolution / format | 32 × 32 px, 3 channels, `uint8` in [0, 255] |
| Labels | 10 mutually exclusive classes, single label per image, human-annotated |
| Label definitions | plane = airplane; car = automobile (sedans, SUVs; *not* pickups); bird; cat; deer; dog; frog; horse; ship; truck = big trucks only (*not* pickups) |
| Licence / usage | Freely available for research and education; cited as Krizhevsky (2009). Not redistributed with this submission. |
| Known issues | Low resolution; curated, centred objects; ≈3 % of test images have near-duplicates in train (Barz & Denzler, 2020) — checked in §3 |
''')
code(r'''
classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
raw_transform = transforms.ToTensor()

full_train_dataset = torchvision.datasets.CIFAR10(root=DATA_DIR, train=True, download=True, transform=raw_transform)
test_dataset_raw = torchvision.datasets.CIFAR10(root=DATA_DIR, train=False, download=True, transform=raw_transform)

train_size, val_size = 45000, 5000
train_subset, val_subset = random_split(full_train_dataset, [train_size, val_size],
                                        generator=torch.Generator().manual_seed(SEED))
train_idx, val_idx = np.array(train_subset.indices), np.array(val_subset.indices)

X_all, y_all = full_train_dataset.data, np.array(full_train_dataset.targets)   # uint8 (50000,32,32,3)
X_tr, y_tr = X_all[train_idx], y_all[train_idx]
X_va, y_va = X_all[val_idx], y_all[val_idx]
X_te, y_te = test_dataset_raw.data, np.array(test_dataset_raw.targets)
print(f"Train: {len(X_tr)} | Validation: {len(X_va)} | Test: {len(X_te)}")
''')

md(r'''### 2.1 Integrity check (missing / corrupt / degenerate samples)''')
code(r'''
def integrity(X, y, name):
    flat = X.reshape(len(X), -1).astype(np.float32)
    per_img_std = flat.std(1)
    return [name, len(X), str(X.shape[1:]), str(X.dtype), int(X.min()), int(X.max()),
            f"{int(y.min())}–{int(y.max())}", int(np.isnan(flat).sum()),
            int((per_img_std == 0).sum()), int((per_img_std < 10).sum())]

hdr = ["Split", "N", "Shape", "dtype", "min", "max", "Label range", "NaN values",
       "Constant images", "Very low-contrast (σ<10)"]
integ = [integrity(X_tr, y_tr, "train"), integrity(X_va, y_va, "val"), integrity(X_te, y_te, "test")]
md_table(hdr, integ)
save_csv("data_integrity.csv", hdr, integ)
assert all(r[7] == 0 and r[8] == 0 for r in integ), "corrupt samples found"
print("No missing, NaN or constant images; all labels in 0..9. Low-contrast images are kept (they are valid, hard samples).")
''')

md(r'''### 2.2 Class balance in every split''')
code(r'''
counts = {n: np.bincount(y, minlength=10) for n, y in [("train", y_tr), ("val", y_va), ("test", y_te)]}
fig, ax = plt.subplots(figsize=(11, 3.8))
w = 0.27
for k, (n, c) in enumerate(counts.items()):
    bars = ax.bar(np.arange(10) + (k - 1) * w, c, w, label=f"{n} (N={c.sum():,})")
ax.set_xticks(range(10)); ax.set_xticklabels(classes)
ax.set_ylabel("Images"); ax.set_title("Class distribution per split (seeded 45k / 5k / 10k split)")
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
savefig("class_distribution.png"); plt.show()

rows = [[classes[i], counts["train"][i], counts["val"][i], counts["test"][i]] for i in range(10)]
md_table(["Class", "Train", "Val", "Test"], rows)
save_csv("class_distribution.csv", ["class", "train", "val", "test"], rows)
print(f"Imbalance ratio (max/min) — train: {counts['train'].max()/counts['train'].min():.3f}, "
      f"val: {counts['val'].max()/counts['val'].min():.3f}, test: {counts['test'].max()/counts['test'].min():.3f}")
''')

md(r'''### 2.3 Representative samples''')
code(r'''
rng = np.random.default_rng(SEED)
fig, axes = plt.subplots(10, 8, figsize=(8, 10.5))
for c in range(10):
    idx = rng.choice(np.where(y_tr == c)[0], 8, replace=False)
    for j, i in enumerate(idx):
        axes[c, j].imshow(X_tr[i]); axes[c, j].axis("off")
    axes[c, 0].text(-4, 16, classes[c], ha="right", va="center", fontsize=10)
plt.suptitle("Random training images per class (intra-class variation in pose, scale, background)", y=0.995)
plt.tight_layout(); savefig("sample_images.png"); plt.show()
''')

md(r'''### 2.4 Pixel statistics and split consistency''')
code(r'''
fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1.1, 1.6]})
for ch, col in enumerate(["#d62728", "#2ca02c", "#1f77b4"]):
    for X, ls, n in [(X_tr, "-", "train"), (X_te, "--", "test")]:
        h, _ = np.histogram(X[..., ch], bins=64, range=(0, 255), density=True)
        axes[0].plot(np.linspace(0, 255, 64), h, ls, color=col, lw=1.2, label=f"{'RGB'[ch]} {n}")
axes[0].set_title("Per-channel intensity distribution"); axes[0].set_xlabel("pixel value"); axes[0].legend(ncol=2, fontsize=8)
mean_imgs = np.concatenate([X_tr[y_tr == c].mean(0) / 255 for c in range(10)], axis=1)
axes[1].imshow(mean_imgs); axes[1].set_xticks(np.arange(10) * 32 + 16); axes[1].set_xticklabels(classes)
axes[1].set_yticks([]); axes[1].grid(False); axes[1].set_title("Mean training image per class (context cues: sky, water, grass)")
plt.tight_layout(); savefig("eda_pixel_statistics.png"); plt.show()
for n, X in [("train", X_tr), ("val", X_va), ("test", X_te)]:
    print(f"{n:>5} per-channel mean (0-1): {np.round(X.reshape(-1,3).mean(0)/255, 4)}")
''')
md(r'''
The train, validation and test intensity distributions overlap almost perfectly, so no covariate shift is expected between splits.
The class-mean images already reveal **context cues** (blue background for *plane*/*ship*, green/brown for *deer*/*frog*/*horse*);
we later test whether the model relies on them (§10).
''')

md(r'''
### 2.5 Normalization statistics — fitted on the training subset only

The mean/std are computed exactly as in the original training run (same code), on the 45,000 training images only, and are
re-used unchanged for validation and test.
''')
code(r'''
train_imgs = torch.stack([img for img, _ in train_subset], dim=3)      # (3, 32, 32, 45000)
mean = train_imgs.view(3, -1).mean(dim=1).tolist()
std = train_imgs.view(3, -1).std(dim=1).tolist()
del train_imgs
print(f"Train mean: {[round(m, 4) for m in mean]}")
print(f"Train std:  {[round(s, 4) for s in std]}")
with open(os.path.join(LOG_DIR, "normalization_stats.json"), "w") as f:
    json.dump({"mean": mean, "std": std, "fitted_on": "45,000-image training subset (seed 42)"}, f, indent=2)
''')

md(r'''
## 3. Data split and leakage checks (D2)

* **Split plan.** Official train (50,000) → seeded random split into **45,000 train / 5,000 validation** (`seed = 42`);
  official **test (10,000)** kept fully held out. CIFAR-10 has no subject/video/machine identifiers, so the only realistic
  leakage paths are (i) overlapping indices, (ii) exact duplicate images, and (iii) near-duplicate images across splits.
* **Preprocessing leakage.** Normalization statistics and the PCA/scaler of the logistic-regression baseline are fitted on
  the training subset only.
''')
code(r'''
assert len(set(train_idx) & set(val_idx)) == 0 and len(train_idx) + len(val_idx) == 50000
md5 = lambda X: np.array([hashlib.md5(x.tobytes()).hexdigest() for x in X])
h_tr, h_va, h_te = md5(X_tr), md5(X_va), md5(X_te)
leak_rows = [
    ["Index overlap train ∩ val", 0],
    ["Exact duplicates within train", len(h_tr) - len(set(h_tr))],
    ["Exact duplicates within test", len(h_te) - len(set(h_te))],
    ["Exact duplicates train ∩ val", len(set(h_tr) & set(h_va))],
    ["Exact duplicates train ∩ test", len(set(h_tr) & set(h_te))],
    ["Exact duplicates val ∩ test", len(set(h_va) & set(h_te))],
]
md_table(["Check", "Count"], leak_rows)
''')
md(r'''
**Near-duplicate search.** Each image is reduced to an 8×8×3 thumbnail, mean-centred and L2-normalised; for every
validation and test image we find its most similar training image (cosine similarity). Pairs above a strict threshold are
flagged as *candidate near-duplicates* (same photograph re-cropped, re-scaled or re-coloured).
''')
code(r'''
def thumb_embed(X):
    t = torch.from_numpy(X).float().permute(0, 3, 1, 2) / 255.
    t = F.adaptive_avg_pool2d(t, 8).reshape(len(X), -1)
    t = t - t.mean(1, keepdim=True)
    return F.normalize(t, dim=1)

def nearest(Q, R, chunk=1000):
    sims, idxs = [], []
    for i in range(0, len(Q), chunk):
        s = Q[i:i + chunk] @ R.T
        v, j = s.max(1); sims.append(v); idxs.append(j)
    return torch.cat(sims).numpy(), torch.cat(idxs).numpy()

E_tr = thumb_embed(X_tr)
sim_te, nn_te = nearest(thumb_embed(X_te), E_tr)
sim_va, nn_va = nearest(thumb_embed(X_va), E_tr)
NEAR_DUP_THR = 0.985
near_dup_test = np.where(sim_te >= NEAR_DUP_THR)[0]
near_dup_val = np.where(sim_va >= NEAR_DUP_THR)[0]
same_label_te = (y_te[near_dup_test] == y_tr[nn_te[near_dup_test]]).mean() if len(near_dup_test) else float("nan")
print(f"Candidate near-duplicates (cos ≥ {NEAR_DUP_THR}): test→train {len(near_dup_test)} "
      f"({100*len(near_dup_test)/len(X_te):.2f} %), val→train {len(near_dup_val)} ({100*len(near_dup_val)/len(X_va):.2f} %)")
print(f"Share of flagged test pairs with the same label: {100*same_label_te:.1f} %")
leak_rows += [[f"Near-duplicate candidates test→train (cos ≥ {NEAR_DUP_THR})", len(near_dup_test)],
              [f"Near-duplicate candidates val→train (cos ≥ {NEAR_DUP_THR})", len(near_dup_val)]]
save_csv("leakage_checks.csv", ["check", "count"], leak_rows)
np.save(os.path.join(LOG_DIR, "near_dup_test_indices.npy"), near_dup_test)

fig = plt.figure(figsize=(13, 4.2))
ax0 = fig.add_axes([0.04, 0.12, 0.26, 0.78])
ax0.hist(sim_te, bins=80, color="#3b82c4", alpha=0.8, label="test→train")
ax0.hist(sim_va, bins=80, color="#e07b39", alpha=0.6, label="val→train")
ax0.axvline(NEAR_DUP_THR, color="k", ls="--", lw=1, label="threshold"); ax0.set_yscale("log")
ax0.set_title("Max cosine similarity to train"); ax0.set_xlabel("similarity"); ax0.legend(fontsize=8)
top = np.argsort(-sim_te)[:8]
for k, i in enumerate(top):
    a = fig.add_axes([0.33 + k * 0.083, 0.52, 0.075, 0.36]); a.imshow(X_te[i]); a.axis("off")
    a.set_title(f"test {classes[y_te[i]]}\n{sim_te[i]:.3f}", fontsize=7)
    b = fig.add_axes([0.33 + k * 0.083, 0.10, 0.075, 0.36]); b.imshow(X_tr[nn_te[i]]); b.axis("off")
    b.set_title(f"train {classes[y_tr[nn_te[i]]]}", fontsize=7)
fig.suptitle("Near-duplicate audit: most similar test/train pairs (top) test image, (bottom) nearest training image", fontsize=10)
savefig("leakage_near_duplicates.png"); plt.show()
''')
md(r'''
**Conclusion of the leakage audit.** There are no index overlaps and no exact duplicates across splits. A small fraction of
test images have a very similar image in the training set — a known property of CIFAR-10 that cannot be removed without
changing the benchmark. Instead of silently ignoring it, §9 reports test accuracy **with and without** these candidates to
show that the headline result is not inflated by memorisation.
''')

md(r'''
## 4. Preprocessing and augmentation (D2)

| Step | Train | Val / Test | Rationale |
|---|---|---|---|
| Decode / `ToTensor` | ✓ | ✓ | `uint8` [0,255] → `float32` [0,1], HWC → CHW |
| Resize | — | — | Native 32×32 kept (the deployment resolution); ResNet stem adapted instead of up-sampling |
| `Normalize(mean, std)` | ✓ | ✓ | Training-subset statistics only (§2.5) |
| `RandomCrop(32, padding=4)` | Exp. 3–5 | — | ±4 px translation invariance |
| `RandomHorizontalFlip(0.5)` | Exp. 3–5 | — | Left–right symmetry of natural objects |
| Label encoding | integer 0–9 | integer 0–9 | Used directly by `CrossEntropyLoss` (equivalent to one-hot) |
| Cleaning | none needed | none needed | §2.1 found no corrupt/missing samples |

Vertical flips, rotations and strong colour jitter were **not** used: they create physically implausible images
(upside-down vehicles) and colour is a legitimate cue for several classes.
''')
code(r'''
base_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])
aug_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

train_data_base = torchvision.datasets.CIFAR10(root=DATA_DIR, train=True, download=False, transform=base_transform)
train_data_aug = torchvision.datasets.CIFAR10(root=DATA_DIR, train=True, download=False, transform=aug_transform)
test_data = torchvision.datasets.CIFAR10(root=DATA_DIR, train=False, download=False, transform=base_transform)

train_set_base, val_set = random_split(train_data_base, [train_size, val_size], generator=torch.Generator().manual_seed(SEED))
train_set_aug, _ = random_split(train_data_aug, [train_size, val_size], generator=torch.Generator().manual_seed(SEED))
assert list(train_set_base.indices) == list(train_idx) and list(val_set.indices) == list(val_idx)

BATCH_SIZE = 128
train_loader_base = DataLoader(train_set_base, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
train_loader_aug = DataLoader(train_set_aug, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

def denorm(t):
    t = t.clone() if torch.is_tensor(t) else torch.tensor(t)
    for c in range(3):
        t[c] = t[c] * std[c] + mean[c]
    return t.permute(1, 2, 0).clamp(0, 1).numpy()

torch.manual_seed(SEED)
fig, axes = plt.subplots(3, 7, figsize=(10, 4.6))
for r, i in enumerate([3, 17, 40]):
    axes[r, 0].imshow(X_tr[i]); axes[r, 0].set_title(f"original ({classes[y_tr[i]]})", fontsize=8)
    for j in range(1, 7):
        img, _ = train_set_aug[i]; axes[r, j].imshow(denorm(img)); axes[r, j].set_title(f"aug #{j}", fontsize=8)
for a in axes.flat: a.axis("off")
plt.suptitle("Training-time augmentation: RandomCrop(32, pad 4) + RandomHorizontalFlip(0.5)")
plt.tight_layout(); savefig("augmentation_examples.png"); plt.show()
''')

md(r'''
## 5. Non-neural baselines (D3)

Two simple benchmarks are built **before** any neural network, so that the value of learned convolutional features can be
quantified:

1. **Majority class** — the accuracy floor (10 % for balanced classes). Any model must beat it.
2. **PCA + multinomial logistic regression on raw pixels** — a linear classifier on a compressed pixel representation.
   `StandardScaler` and `PCA` are fitted on the training subset only; the number of components and the inverse
   regularisation strength `C` are selected on the validation split.

The shallow `BaselineCNN` (§6, Exp. 1) is the third, neural baseline.
''')
code(r'''
Xtr_f = X_tr.reshape(len(X_tr), -1).astype(np.float32) / 255.
Xva_f = X_va.reshape(len(X_va), -1).astype(np.float32) / 255.

t0 = time.time()
dummy = DummyClassifier(strategy="most_frequent").fit(Xtr_f, y_tr)
p = dummy.predict(Xva_f)
baseline_results = {"majority": {"val_acc": 100 * accuracy_score(y_va, p),
                                 "val_f1": 100 * f1_score(y_va, p, average="macro"), "fit_s": time.time() - t0}}

scaler = StandardScaler().fit(Xtr_f)
Ztr_full, Zva_full = scaler.transform(Xtr_f), scaler.transform(Xva_f)
pca = PCA(n_components=200, random_state=SEED).fit(Ztr_full)
Ptr, Pva = pca.transform(Ztr_full), pca.transform(Zva_full)

grid = []
for n_comp in (50, 100, 200):
    for C in (0.001, 0.01, 0.1):
        t0 = time.time()
        clf = LogisticRegression(C=C, max_iter=3000).fit(Ptr[:, :n_comp], y_tr)
        pv = clf.predict(Pva[:, :n_comp])
        grid.append([n_comp, str(C), 100 * accuracy_score(y_tr, clf.predict(Ptr[:, :n_comp])),
                     100 * accuracy_score(y_va, pv), 100 * f1_score(y_va, pv, average="macro"), time.time() - t0])
md_table(["PCA comps", "C", "Train acc %", "Val acc %", "Val macro-F1 %", "Fit time s"], grid)
save_csv("baseline_logreg_grid.csv", ["pca_components", "C", "train_acc", "val_acc", "val_macro_f1", "fit_s"], grid)
best = max(grid, key=lambda r: r[3])
print(f"Selected on validation: PCA={best[0]} components, C={best[1]} -> val acc {best[3]:.2f} %, "
      f"explained variance {100*pca.explained_variance_ratio_[:best[0]].sum():.1f} %")
logreg = LogisticRegression(C=float(best[1]), max_iter=3000).fit(Ptr[:, :best[0]], y_tr)
LOGREG_NCOMP = best[0]
baseline_results["logreg"] = {"val_acc": best[3], "val_f1": best[4], "train_acc": best[2], "fit_s": best[5],
                              "pca_components": best[0], "C": best[1]}
pv = logreg.predict(Pva[:, :LOGREG_NCOMP])
pr, rc, f1c, _ = precision_recall_fscore_support(y_va, pv)
md_table(["Class", "Val recall (LogReg)", "Val F1 (LogReg)"], [[classes[i], rc[i], f1c[i]] for i in range(10)], "{:.3f}")
''')
md(r'''
**What the baselines reveal.** The linear model clearly beats the majority floor but stays far below the CNNs (§7). Its
per-class profile is informative: it does comparatively well on classes with a distinctive global colour layout or silhouette
(*ship*, *horse*, *car*, *plane*, *truck*: F1 0.47–0.53) and fails on the animal classes that differ mainly in **local shape**
(*cat*, *deer*, *bird*, *dog*: F1 0.29–0.35). A linear map over pixel principal components cannot represent translation-invariant, local part features — this is
precisely the inductive bias that convolution + pooling adds, and it motivates the CNN design below. The small
train/validation gap of the linear model also shows it is limited by **bias (underfitting), not variance**.
''')

md(r'''
## 6. Architectures (D4)

### 6.1 Model definitions (identical to the code that produced the checkpoints)
''')
code(r'''
class BaselineCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(BaselineCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 16x16
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)   # 8x8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


class CustomDeepCNN(nn.Module):
    def __init__(self, num_classes=10, dropout_rate=0.3):
        super(CustomDeepCNN, self).__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2, 2)  # 16x16
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2, 2)  # 8x8
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.MaxPool2d(2, 2)  # 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.classifier(x)


def get_resnet18_cifar(num_classes=10, pretrained=True):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
''')

md(r'''### 6.2 Model summaries (output shape and parameters per layer) and compute cost''')
code(r'''
def layer_table(model, top_level=False):
    rows, hooks = [], []
    mods = list(model.named_children()) if top_level else \
        [(n, m) for n, m in model.named_modules() if len(list(m.children())) == 0]
    def mk(name):
        def hook(m, i, o):
            rows.append([name, m.__class__.__name__, "×".join(map(str, o.shape[1:])),
                         sum(q.numel() for q in m.parameters())])
        return hook
    for n, m in mods:
        hooks.append(m.register_forward_hook(mk(n)))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, 32, 32))
    for h in hooks:
        h.remove()
    return rows

def count_macs(model):
    macs, hooks = [0], []
    def conv_hook(m, i, o): macs[0] += o[0].numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
    def lin_hook(m, i, o): macs[0] += m.in_features * m.out_features
    for m in model.modules():
        if isinstance(m, nn.Conv2d): hooks.append(m.register_forward_hook(conv_hook))
        if isinstance(m, nn.Linear): hooks.append(m.register_forward_hook(lin_hook))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, 32, 32))
    for h in hooks: h.remove()
    return macs[0]

n_params = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
arch_info = {}
for key, name, ctor, top in [("baseline", "BaselineCNN", lambda: BaselineCNN(), False),
                             ("custom", "CustomDeepCNN", lambda: CustomDeepCNN(dropout_rate=0.4), False),
                             ("resnet18", "Adapted ResNet-18", lambda: get_resnet18_cifar(pretrained=False), True)]:
    m = ctor()
    arch_info[key] = {"params": n_params(m), "macs": count_macs(m)}
    display(Markdown(f"**{name}** — trainable parameters: **{arch_info[key]['params']:,}**, "
                     f"multiply–accumulates per image: **{arch_info[key]['macs']/1e6:.1f} M MACs** "
                     f"(≈ {2*arch_info[key]['macs']/1e9:.3f} GFLOPs)"))
    md_table(["Layer", "Type", "Output shape", "Params"], layer_table(m, top_level=top))
with open(os.path.join(LOG_DIR, "architecture_info.json"), "w") as f:
    json.dump(arch_info, f, indent=2)
''')

md(r'''### 6.3 Architecture diagrams''')
code(r'''
def draw_pipeline(ax, stages, title):
    n = len(stages)
    ax.set_xlim(0, n); ax.set_ylim(0, 1); ax.axis("off")
    for i, (label, shape, color) in enumerate(stages):
        ax.add_patch(FancyBboxPatch((i + 0.07, 0.18), 0.86, 0.64, boxstyle="round,pad=0.02",
                                    fc=color, ec="#444", lw=0.9))
        ax.text(i + 0.5, 0.58, label, ha="center", va="center", fontsize=7.6)
        ax.text(i + 0.5, 0.27, shape, ha="center", va="center", fontsize=7, color="#333", style="italic")
        if i < n - 1:
            ax.annotate("", xy=(i + 1.07, 0.5), xytext=(i + 0.93, 0.5), arrowprops=dict(arrowstyle="->", lw=1.1))
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold")

C_IN, C_CONV, C_POOL, C_FC, C_RES, C_OUT = "#eeeeee", "#cfe2f3", "#fce5cd", "#d9ead3", "#e6d5f5", "#f4cccc"
fig, axes = plt.subplots(3, 1, figsize=(15, 6.6))
draw_pipeline(axes[0], [
    ("Input", "3×32×32", C_IN), ("Conv3×3,16\nReLU", "16×32×32", C_CONV), ("MaxPool 2×2", "16×16×16", C_POOL),
    ("Conv3×3,32\nReLU", "32×16×16", C_CONV), ("MaxPool 2×2", "32×8×8", C_POOL), ("Flatten", "2048", C_IN),
    ("FC 128\nReLU", "128", C_FC), ("FC 10", "logits", C_FC), ("Softmax /\nCross-entropy", "10 probs", C_OUT)],
    f"(a) BaselineCNN — {arch_info['baseline']['params']:,} parameters")
draw_pipeline(axes[1], [
    ("Input", "3×32×32", C_IN), ("Block1: [Conv3×3,64\nBN, ReLU] ×2\nMaxPool", "64×16×16", C_CONV),
    ("Block2: [Conv3×3,128\nBN, ReLU] ×2\nMaxPool", "128×8×8", C_CONV), ("Block3: Conv3×3,256\nBN, ReLU\nMaxPool", "256×4×4", C_CONV),
    ("Flatten", "4096", C_IN), ("FC 512, ReLU\nDropout p", "512", C_FC), ("FC 10", "logits", C_FC),
    ("Softmax /\nCross-entropy", "10 probs", C_OUT)],
    f"(b) CustomDeepCNN — {arch_info['custom']['params']:,} parameters (p = 0 in Exp. 2, p = 0.4 in Exp. 3)")
draw_pipeline(axes[2], [
    ("Input", "3×32×32", C_IN), ("Stem: Conv3×3,64\nstride 1, BN, ReLU\n(no max-pool)", "64×32×32", C_CONV),
    ("layer1\n2×BasicBlock", "64×32×32", C_RES), ("layer2\n2×BasicBlock, s2", "128×16×16", C_RES),
    ("layer3\n2×BasicBlock, s2", "256×8×8", C_RES), ("layer4\n2×BasicBlock, s2", "512×4×4", C_RES),
    ("Global\nAvgPool", "512", C_POOL), ("FC 10", "logits", C_FC), ("Softmax /\nCross-entropy", "10 probs", C_OUT)],
    f"(c) Adapted ResNet-18 — {arch_info['resnet18']['params']:,} parameters "
    "(BasicBlock: y = ReLU(BN(Conv(ReLU(BN(Conv x)))) + shortcut(x)))")
plt.tight_layout(); savefig("architecture_diagrams.png"); plt.show()
''')
md(r'''
### 6.4 Forward flow, activations, output layer and loss

For a convolutional layer with weights $W\in\mathbb{R}^{C_{out}\times C_{in}\times 3\times 3}$, stride 1 and padding 1:
$\;Y_{o,i,j} = b_o + \sum_{c}\sum_{u,v} W_{o,c,u,v}\,X_{c,i+u-1,j+v-1}$ (spatial size preserved).
Batch normalisation: $z = \gamma\,(y-\mu_\mathcal{B})/\sqrt{\sigma^2_\mathcal{B}+\epsilon} + \beta$. Activation: $\mathrm{ReLU}(z)=\max(0,z)$.
Max-pooling 2×2 halves each spatial dimension. A residual BasicBlock computes $y = \mathrm{ReLU}(\mathcal{F}(x) + W_s x)$.

**Custom CNN forward pass:** $x \xrightarrow{\text{B1}} h_1\in\mathbb{R}^{64\times16\times16} \xrightarrow{\text{B2}} h_2\in\mathbb{R}^{128\times8\times8}
\xrightarrow{\text{B3}} h_3\in\mathbb{R}^{256\times4\times4} \xrightarrow{\text{flatten}} \mathbb{R}^{4096}
\xrightarrow{W_1,\ \mathrm{ReLU},\ \text{Dropout}} \mathbb{R}^{512} \xrightarrow{W_2} z\in\mathbb{R}^{10}$.

**Output layer.** A linear layer produces 10 logits $z$; softmax $\hat p_k = e^{z_k}/\sum_j e^{z_j}$ gives class probabilities and
$\hat y=\arg\max_k \hat p_k$.

**Loss.** Mean categorical cross-entropy $\mathcal{L} = -\frac1N\sum_n \log \hat p_{n,t_n}$ (implemented by `nn.CrossEntropyLoss`, which
fuses log-softmax and NLL for numerical stability). Weight decay adds $\tfrac{\lambda}{2}\lVert\theta\rVert^2$ (decoupled in AdamW).

**Design rationale.** ReLU avoids saturating gradients; BatchNorm stabilises the deeper custom network and permits lr = 1e-3 with Adam;
channel doubling with spatial halving keeps per-layer compute roughly constant; ResNet's stem is changed to 3×3/stride 1 with no
max-pool so that a 32×32 image is not reduced to 8×8 before the first residual stage (the ImageNet stem would leave a 1×1 map at
layer4). **Initialisation:** PyTorch defaults (Kaiming-uniform for conv/linear, γ=1, β=0 for BN) for all randomly initialised
layers; ImageNet weights for ResNet-18 `bn1`, `layer1`–`layer4` in Exp. 4.
''')

md(r'''
## 7. Training (D4/D5)

| Setting | Exp 1 Baseline | Exp 2 CustomDeepCNN (raw) | Exp 3 CustomDeepCNN (improved) | Exp 4 ResNet-18 (pretrained) | Exp 5 ResNet-18 (scratch, ablation) |
|---|---|---|---|---|---|
| Init | random | random | random | ImageNet (except `conv1`, `fc`) | random |
| Optimizer | Adam | Adam | AdamW | SGD, momentum 0.9 | SGD, momentum 0.9 |
| LR | 1e-3 | 1e-3 | 1e-3 | 1e-2 | 1e-2 |
| Weight decay | 0 | 0 | 1e-4 (decoupled) | 5e-4 | 5e-4 |
| Schedule | constant | constant | cosine, T_max = 10 | cosine, T_max = 8 | cosine, T_max = 8 |
| Epochs | 5 | 8 | 10 | 8 | 8 |
| Batch size | 128 | 128 | 128 | 128 | 128 |
| Dropout | — | 0 | 0.4 | — | — |
| Augmentation | none | none | crop + flip | crop + flip | crop + flip |
| Loss | CE | CE | CE | CE | CE |
| Checkpoint | best val acc | best val acc | best val acc | best val acc | best val acc |

**Stopping criterion:** fixed epoch budget (CPU constraint) with *best-validation-accuracy checkpointing*, i.e. early stopping by
checkpoint selection. **Hardware:** see §0 (CPU only, no GPU).
''')
code(r'''
def train_and_evaluate(model, train_loader, val_loader, epochs, optimizer, scheduler=None, save_name="model.pth"):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0
    start_time = time.time()
    for epoch in range(epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        train_loss, train_acc = running_loss / total, 100. * correct / total

        model.eval()
        val_running_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_running_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        val_loss, val_acc = val_running_loss / val_total, 100. * val_correct / val_total
        if scheduler:
            scheduler.step()
        for k, v in zip(history, (train_loss, train_acc, val_loss, val_acc)):
            history[k].append(v)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_name)
        print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")
    elapsed_time = time.time() - start_time
    print(f"--> Finished in {elapsed_time:.1f}s | Best Val Acc: {best_val_acc:.2f}%\n")
    history.update(best_val_acc=best_val_acc, total_time_s=elapsed_time)
    return history
''')
code(r'''
EXP = {  # key: (label, model constructor, checkpoint)
    "baseline":         ("Exp 1 · BaselineCNN",                 lambda: BaselineCNN(),                          "best_baseline.pth"),
    "main_no_aug":      ("Exp 2 · CustomDeepCNN (raw)",         lambda: CustomDeepCNN(dropout_rate=0.0),        "best_main_no_aug.pth"),
    "custom_improved":  ("Exp 3 · CustomDeepCNN (improved)",    lambda: CustomDeepCNN(dropout_rate=0.4),        "best_custom_improved.pth"),
    "resnet18_scratch": ("Exp 5 · ResNet-18 scratch (ablation)", lambda: get_resnet18_cifar(pretrained=False),  "best_resnet18_scratch.pth"),
    "resnet18":         ("Exp 4 · ResNet-18 pretrained",        lambda: get_resnet18_cifar(pretrained=False),  "best_resnet18.pth"),
}
ckpt = lambda k: os.path.join(CKPT_DIR, EXP[k][2])

if RUN_TRAINING:
    set_seed(SEED)
    histories = {}
    m = BaselineCNN()
    histories["baseline"] = train_and_evaluate(m, train_loader_base, val_loader, 5,
                                               optim.Adam(m.parameters(), lr=1e-3), save_name=ckpt("baseline"))
    m = CustomDeepCNN(dropout_rate=0.0)
    histories["main_no_aug"] = train_and_evaluate(m, train_loader_base, val_loader, 8,
                                                  optim.Adam(m.parameters(), lr=1e-3), save_name=ckpt("main_no_aug"))
    m = CustomDeepCNN(dropout_rate=0.4); o = optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    histories["custom_improved"] = train_and_evaluate(m, train_loader_aug, val_loader, 10, o,
                                                      optim.lr_scheduler.CosineAnnealingLR(o, T_max=10), ckpt("custom_improved"))
    for key, pre in [("resnet18", True), ("resnet18_scratch", False)]:
        m = get_resnet18_cifar(pretrained=pre); o = optim.SGD(m.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
        histories[key] = train_and_evaluate(m, train_loader_aug, val_loader, 8, o,
                                            optim.lr_scheduler.CosineAnnealingLR(o, T_max=8), ckpt(key))
    with open(os.path.join(LOG_DIR, "training_history.json"), "w") as f:
        json.dump(histories, f, indent=2)
else:
    with open(os.path.join(LOG_DIR, "training_history.json")) as f:
        histories = json.load(f)
    p = os.path.join(LOG_DIR, "history_resnet18_scratch.json")
    if os.path.exists(p) and os.path.exists(ckpt("resnet18_scratch")):
        with open(p) as f:
            histories["resnet18_scratch"] = json.load(f)
    for key in EXP:
        if key not in histories:
            print(f"[skip] {EXP[key][0]}: no history found"); continue
        h = histories[key]
        print(f"=== {EXP[key][0]} (logged history) ===")
        for e in range(len(h["val_acc"])):
            print(f"Epoch [{e+1}/{len(h['val_acc'])}] | Train Loss: {h['train_loss'][e]:.4f}, Acc: {h['train_acc'][e]:.2f}% | "
                  f"Val Loss: {h['val_loss'][e]:.4f}, Acc: {h['val_acc'][e]:.2f}%")
        print(f"--> Training time {h['total_time_s']:.1f}s | Best Val Acc: {h['best_val_acc']:.2f}%\n")
EXP_KEYS = [k for k in ["baseline", "main_no_aug", "custom_improved", "resnet18", "resnet18_scratch"] if k in histories]
''')

md(r'''### 7.1 Learning curves''')
code(r'''
def plot_learning_curves(history, title, filename):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.8))
    ep = range(1, len(history['train_loss']) + 1)
    best = int(np.argmax(history['val_acc'])) + 1
    ax1.plot(ep, history['train_loss'], "o-", label='Train loss'); ax1.plot(ep, history['val_loss'], "s-", label='Val loss')
    ax1.set_title(f'{title} — loss'); ax1.set_xlabel('Epoch'); ax1.set_ylabel('Cross-entropy'); ax1.legend()
    ax2.plot(ep, history['train_acc'], "o-", label='Train acc'); ax2.plot(ep, history['val_acc'], "s-", label='Val acc')
    ax2.axvline(best, color="k", ls=":", lw=1, label=f"best val (epoch {best})")
    ax2.set_title(f'{title} — accuracy'); ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy (%)'); ax2.legend()
    plt.tight_layout(); savefig(filename); plt.show()

CURVE_FILES = {"baseline": "curve_baseline.png", "main_no_aug": "curve_main_no_aug.png",
               "custom_improved": "curve_custom_improved.png", "resnet18": "curve_resnet18.png",
               "resnet18_scratch": "curve_resnet18_scratch.png"}
for k in EXP_KEYS:
    plot_learning_curves(histories[k], EXP[k][0], CURVE_FILES[k])

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for k in EXP_KEYS:
    h = histories[k]; ep = np.arange(1, len(h["val_acc"]) + 1); c = PALETTE[k]
    axes[0].plot(ep, h["val_acc"], "o-", color=c, label=EXP[k][0])
    axes[1].plot(ep, np.array(h["train_acc"]) - np.array(h["val_acc"]), "o-", color=c)
    axes[2].plot(ep, h["val_loss"], "o-", color=c)
axes[0].set_title("Validation accuracy (%)"); axes[1].set_title("Generalisation gap: train − val acc (pp)")
axes[1].axhline(0, color="k", lw=0.8); axes[2].set_title("Validation loss")
for a in axes: a.set_xlabel("Epoch")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.06))
plt.tight_layout(); savefig("learning_curves_comparison.png"); plt.show()
''')

md(r'''
## 8. Diagnosis and improvement study (D5)

The table quantifies each run's learning behaviour from its curves. *Gap* = train accuracy − validation accuracy (percentage points);
*val-loss rises* counts epochs in which validation loss increased versus the previous epoch (instability / over-fitting indicator).
''')
code(r'''
diag = []
for k in EXP_KEYS:
    h = histories[k]
    ta, va, vl = map(np.array, (h["train_acc"], h["val_acc"], h["val_loss"]))
    b = int(np.argmax(va))
    diag.append([EXP[k][0], len(va), ta[-1], va[b], b + 1, ta[b] - va[b], ta[-1] - va[-1],
                 int(np.argmin(vl)) + 1, int((np.diff(vl) > 0).sum()), h["total_time_s"] / 60])
hdr = ["Experiment", "Epochs", "Final train acc", "Best val acc", "Best epoch", "Gap @best",
       "Gap @final", "Min val-loss epoch", "Val-loss rises", "Train time (min)"]
md_table(hdr, diag)
save_csv("diagnosis_table.csv", hdr, diag)
''')
md(r'''
DIAGNOSIS_TEXT_PLACEHOLDER
''')

md(r'''
## 9. Final test evaluation of frozen models (D6)

**Model selection (validation only).** The final model is the run with the highest best-epoch validation accuracy. This choice
is made *before* the test set is loaded into any model. All frozen checkpoints are then evaluated on the test set once, purely
for reporting/comparison — no design decision is revisited afterwards.
''')
code(r'''
FINAL_KEY = max(EXP_KEYS, key=lambda k: histories[k]["best_val_acc"])
print(f"Selected on validation: {EXP[FINAL_KEY][0]} (best val acc {histories[FINAL_KEY]['best_val_acc']:.2f} %)")

@torch.no_grad()
def get_logits(model, loader):
    model.eval()
    outs, ys = [], []
    for x, y in loader:
        outs.append(model(x.to(device)).cpu()); ys.append(y)
    return torch.cat(outs), torch.cat(ys).numpy()

loaded, test_logits, val_logits = {}, {}, {}
for k in EXP_KEYS:
    m = EXP[k][1]()
    m.load_state_dict(torch.load(ckpt(k), map_location=device))
    loaded[k] = m.to(device).eval()
    t0 = time.time()
    test_logits[k], y_test = get_logits(loaded[k], test_loader)
    val_logits[k], y_val = get_logits(loaded[k], val_loader)
    acc_v = 100 * (val_logits[k].argmax(1).numpy() == y_val).mean()
    acc_t = 100 * (test_logits[k].argmax(1).numpy() == y_test).mean()
    print(f"{EXP[k][0]:<40} val acc (recomputed) {acc_v:6.2f} % | test acc {acc_t:6.2f} % | {time.time()-t0:.0f}s")
assert (y_test == y_te).all()
''')

md(r'''### 9.1 Comparison table with 95 % bootstrap confidence intervals, size and CPU latency''')
code(r'''
def macro_f1_fast(y, p, k=10):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    prec, rec = tp / np.maximum(cm.sum(0), 1), tp / np.maximum(cm.sum(1), 1)
    return np.mean(np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0))

def bootstrap_ci(y, p, n=2000, seed=SEED):
    rng = np.random.default_rng(seed); N = len(y); a, f = [], []
    for _ in range(n):
        i = rng.integers(0, N, N); a.append((y[i] == p[i]).mean()); f.append(macro_f1_fast(y[i], p[i]))
    return 100 * np.percentile(a, [2.5, 97.5]), 100 * np.percentile(f, [2.5, 97.5])

def cpu_latency_ms(model, n=200, warmup=20, batch=1):
    model = model.to("cpu").eval(); x = torch.randn(batch, 3, 32, 32)
    with torch.no_grad():
        for _ in range(warmup): model(x)
        ts = []
        for _ in range(n):
            t = time.perf_counter(); model(x); ts.append(time.perf_counter() - t)
    return 1000 * float(np.median(ts))

preds = {k: test_logits[k].argmax(1).numpy() for k in EXP_KEYS}
dedup_mask = np.ones(len(y_test), bool); dedup_mask[near_dup_test] = False
comp, metrics = [], {}
for k in EXP_KEYS:
    p = preds[k]
    acc, f1 = 100 * accuracy_score(y_test, p), 100 * f1_score(y_test, p, average="macro")
    ci_a, ci_f = bootstrap_ci(y_test, p)
    size_mb = os.path.getsize(ckpt(k)) / 1e6
    arch = "baseline" if k == "baseline" else ("resnet18" if "resnet" in k else "custom")
    lat1 = cpu_latency_ms(loaded[k]); lat128 = cpu_latency_ms(loaded[k], n=10, warmup=2, batch=128)
    acc_dedup = 100 * (p[dedup_mask] == y_test[dedup_mask]).mean()
    metrics[k] = dict(val_acc=histories[k]["best_val_acc"], test_acc=acc, test_acc_ci=ci_a.tolist(), test_f1=f1,
                      test_f1_ci=ci_f.tolist(), test_acc_dedup=acc_dedup, params=arch_info[arch]["params"],
                      macs=arch_info[arch]["macs"], size_mb=size_mb, latency_ms_b1=lat1,
                      throughput_img_s=128 / (lat128 / 1000), train_time_min=histories[k]["total_time_s"] / 60)
    comp.append([EXP[k][0], f"{arch_info[arch]['params']/1e6:.2f} M", f"{arch_info[arch]['macs']/1e6:.0f} M",
                 f"{size_mb:.1f}", f"{lat1:.2f}", f"{histories[k]['total_time_s']/60:.1f}",
                 f"{histories[k]['best_val_acc']:.2f}", f"{acc:.2f} [{ci_a[0]:.2f}, {ci_a[1]:.2f}]",
                 f"{f1:.2f} [{ci_f[0]:.2f}, {ci_f[1]:.2f}]", f"{acc_dedup:.2f}"])
for k in ("majority", "logreg"):
    if k == "majority":
        p = np.full_like(y_test, dummy.predict(X_te[:1].reshape(1, -1).astype(np.float32) / 255.)[0])
        label = "Majority class"
    else:
        p = logreg.predict(pca.transform(scaler.transform(X_te.reshape(len(X_te), -1).astype(np.float32) / 255.))[:, :LOGREG_NCOMP])
        label = f"PCA({LOGREG_NCOMP}) + LogReg"
    acc, f1 = 100 * accuracy_score(y_test, p), 100 * f1_score(y_test, p, average="macro")
    ci_a, ci_f = bootstrap_ci(y_test, p)
    preds[k] = p
    metrics[k] = dict(val_acc=baseline_results[k]["val_acc"], test_acc=acc, test_f1=f1,
                      test_acc_ci=ci_a.tolist(), test_f1_ci=ci_f.tolist())
    comp.insert(0 if k == "majority" else 1, [label, "—", "—", "—", "—", f"{baseline_results[k]['fit_s']/60:.1f}",
                 f"{baseline_results[k]['val_acc']:.2f}", f"{acc:.2f} [{ci_a[0]:.2f}, {ci_a[1]:.2f}]",
                 f"{f1:.2f} [{ci_f[0]:.2f}, {ci_f[1]:.2f}]", "—"])
hdr = ["Model", "Params", "MACs/img", "Size (MB)", "CPU latency (ms, b=1)", "Train time (min)",
       "Best val acc %", "Test acc % [95% CI]", "Test macro-F1 % [95% CI]", "Test acc % (near-dups removed)"]
md_table(hdr, comp)
save_csv("model_comparison.csv", hdr, comp)
with open(os.path.join(TAB_DIR, "final_metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
''')
code(r'''
def mcnemar(a, b, y):
    """Exact McNemar test on paired predictions of two models."""
    ca, cb = a == y, b == y
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return n01, n10, binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0

pairs = [("main_no_aug", "baseline"), ("custom_improved", "main_no_aug"), ("resnet18", "custom_improved"),
         ("resnet18", "resnet18_scratch"), ("resnet18_scratch", "custom_improved")]
mc_rows = []
for a, b in pairs:
    if a in preds and b in preds:
        n01, n10, pv = mcnemar(preds[a], preds[b], y_test)
        mc_rows.append([f"{EXP[a][0]} vs {EXP[b][0]}", n01, n10,
                        f"{metrics[a]['test_acc']-metrics[b]['test_acc']:+.2f}", f"{pv:.2e}"])
hdr = ["Comparison (A vs B)", "A right, B wrong", "A wrong, B right", "Δ acc (pp)", "McNemar p-value"]
md_table(hdr, mc_rows)
save_csv("mcnemar_tests.csv", hdr, mc_rows)
''')

md(r'''### 9.2 Final model: per-class metrics and confusion matrix''')
code(r'''
yp = preds[FINAL_KEY]
print(f"=== FINAL UNSEEN TEST RESULTS — {EXP[FINAL_KEY][0]} ===")
print(f"Test Accuracy : {100*accuracy_score(y_test, yp):.2f} %  95% CI {metrics[FINAL_KEY]['test_acc_ci'][0]:.2f}–{metrics[FINAL_KEY]['test_acc_ci'][1]:.2f}")
print(f"Macro-F1      : {100*f1_score(y_test, yp, average='macro'):.2f} %  95% CI {metrics[FINAL_KEY]['test_f1_ci'][0]:.2f}–{metrics[FINAL_KEY]['test_f1_ci'][1]:.2f}\n")
print(classification_report(y_test, yp, target_names=classes, digits=4))
pr, rc, f1c, sup = precision_recall_fscore_support(y_test, yp)
rows = [[classes[i], f"{pr[i]:.4f}", f"{rc[i]:.4f}", f"{f1c[i]:.4f}", int(sup[i])] for i in range(10)]
save_csv("per_class_metrics_final.csv", ["class", "precision", "recall", "f1", "support"], rows)

cm = confusion_matrix(y_test, yp)
np.savetxt(os.path.join(TAB_DIR, "confusion_matrix_final.csv"), cm, fmt="%d", delimiter=",",
           header=",".join(classes), comments="")
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
for ax, M, ttl, fmt in [(axes[0], cm, "Counts", "d"), (axes[1], cm / cm.sum(1, keepdims=True), "Row-normalised (recall)", ".2f")]:
    im = ax.imshow(M, cmap="Blues"); ax.grid(False)
    ax.set(xticks=range(10), yticks=range(10), xticklabels=classes, yticklabels=classes,
           xlabel="Predicted label", ylabel="True label", title=f"Confusion matrix — {ttl}")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, format(M[i, j], fmt), ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > M.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
plt.suptitle(f"{EXP[FINAL_KEY][0]} — held-out test set (10,000 images)")
plt.tight_layout(); savefig("confusion_matrix.png"); plt.show()

fig, ax = plt.subplots(figsize=(13, 3.8))
ks = [k for k in ["logreg", "baseline", "main_no_aug", "custom_improved", "resnet18_scratch", "resnet18"] if k in preds]
w = 0.8 / len(ks)
for i, k in enumerate(ks):
    f = precision_recall_fscore_support(y_test, preds[k], zero_division=0)[2]
    lab = f"PCA+LogReg" if k == "logreg" else EXP[k][0]
    ax.bar(np.arange(10) + (i - len(ks) / 2 + 0.5) * w, f, w, label=lab, color=PALETTE.get(k, "#cccccc"))
ax.set_xticks(range(10)); ax.set_xticklabels(classes); ax.set_ylabel("Test F1"); ax.set_ylim(0, 1)
ax.set_title("Per-class test F1 for every model"); ax.legend(ncol=3, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.38), frameon=False)
savefig("per_class_f1_comparison.png"); plt.show()
''')

md(r'''
## 10. Error analysis (D6)

### 10.1 Structure of the errors
''')
code(r'''
probs_test = F.softmax(test_logits[FINAL_KEY], 1).numpy()
conf = probs_test.max(1)
err = np.where(yp != y_test)[0]; ok = np.where(yp == y_test)[0]
off = [(cm[i, j], classes[i], classes[j]) for i in range(10) for j in range(10) if i != j]
off.sort(reverse=True)
rows = [[f"{a} → {b}", n, f"{100*n/len(err):.1f} %"] for n, a, b in off[:10]]
md_table(["True → predicted", "Count", "Share of all errors"], rows)
save_csv("top_confusions.csv", ["pair", "count", "share_of_errors"], rows)

ANIMALS = {2, 3, 4, 5, 6, 7}
grp = {"animal → animal": 0, "vehicle → vehicle": 0, "animal → vehicle": 0, "vehicle → animal": 0}
for i in err:
    a, b = y_test[i] in ANIMALS, yp[i] in ANIMALS
    grp[("animal" if a else "vehicle") + " → " + ("animal" if b else "vehicle")] += 1
md_table(["Error category", "Count", "Share"], [[g, n, f"{100*n/len(err):.1f} %"] for g, n in grp.items()])
save_csv("error_categories.csv", ["category", "count"], list(grp.items()))
print(f"Total errors: {len(err)} / {len(y_test)} | mean confidence on correct: {conf[ok].mean():.3f}, on errors: {conf[err].mean():.3f}")
''')

md(r'''### 10.2 Qualitative examples — successes, confident failures and ambiguous failures''')
code(r'''
def show(ax, i, color):
    ax.imshow(X_te[i]); ax.axis("off")
    ax.set_title(f"T: {classes[y_test[i]]}\nP: {classes[yp[i]]} ({conf[i]:.2f})", fontsize=8, color=color)

rng = np.random.default_rng(SEED)
succ = rng.choice(ok, 8, replace=False)
confident_err = err[np.argsort(-conf[err])][:8]
top2 = np.sort(probs_test, 1)[:, -2:]; margin = top2[:, 1] - top2[:, 0]
ambiguous_err = err[np.argsort(margin[err])][:8]
fig, axes = plt.subplots(3, 8, figsize=(14, 6.4))
for r, (idx, col, name) in enumerate([(succ, "green", "Random\nsuccesses"),
                                      (confident_err, "red", "Most confident\nfailures"),
                                      (ambiguous_err, "darkorange", "Ambiguous failures\n(small top-2 margin)")]):
    for c, i in enumerate(idx):
        show(axes[r, c], i, col)
    axes[r, 0].text(-0.12, 0.5, name, transform=axes[r, 0].transAxes, rotation=90, ha="center", va="center",
                    fontsize=9, fontweight="bold", color=col)
plt.suptitle("Qualitative test examples (T = true, P = predicted, confidence in brackets)")
plt.tight_layout(); savefig("error_analysis_examples.png"); plt.show()

rows = [[int(i), classes[y_test[i]], classes[yp[i]], f"{conf[i]:.3f}", f"{margin[i]:.3f}"] for i in confident_err]
save_csv("most_confident_errors.csv", ["test_index", "true", "pred", "confidence", "top2_margin"], rows)

fig, axes = plt.subplots(3, 8, figsize=(14, 6.2))
for r, (a, b) in enumerate([("cat", "dog"), ("car", "truck"), ("plane", "ship")]):
    ia, ib = classes.index(a), classes.index(b)
    ab = err[(y_test[err] == ia) & (yp[err] == ib)][:4]; ba = err[(y_test[err] == ib) & (yp[err] == ia)][:4]
    for c, i in enumerate(list(ab) + list(ba)):
        show(axes[r, c], i, "red")
    for c in range(len(ab) + len(ba), 8):
        axes[r, c].axis("off")
plt.suptitle("Dominant confusion pairs: cat↔dog, car↔truck, plane↔ship")
plt.tight_layout(); savefig("error_pairs.png"); plt.show()
''')

md(r'''
### 10.3 Grad-CAM: what image regions drive the decision?

Grad-CAM (Selvaraju et al., 2017) weights the `layer3` feature maps (8×8) of the final ResNet-18 by the gradient of the predicted
logit and up-samples the result to 32×32. It is used to test the *background-shortcut* hypothesis suggested by the class-mean images (§2.4).
''')
code(r'''
class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        self.h = layer.register_forward_hook(self._fwd)
    def _fwd(self, m, i, o):
        self.acts = o
        o.register_hook(lambda g: setattr(self, "grads", g))
    def __call__(self, x):
        self.model.zero_grad()
        out = self.model(x)
        cls = out.argmax(1)
        out[torch.arange(len(x)), cls].sum().backward()
        w = self.grads.mean((2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(32, 32), mode="bilinear", align_corners=False)
        cam = cam / (cam.amax((2, 3), keepdim=True) + 1e-8)
        return cam.squeeze(1).detach().cpu().numpy()
    def remove(self): self.h.remove()

final_model = loaded[FINAL_KEY]
cam_model = get_resnet18_cifar(pretrained=False); cam_model.load_state_dict(final_model.state_dict()); cam_model.eval()
gc = GradCAM(cam_model, cam_model.layer3)
iplane, iship, icat, idog = (classes.index(c) for c in ("plane", "ship", "cat", "dog"))
sel = list(err[(y_test[err] == iplane) & (yp[err] == iship)][:3]) + list(err[(y_test[err] == iship) & (yp[err] == iplane)][:3]) + \
      list(ok[y_test[ok] == iplane][:3]) + list(ok[y_test[ok] == iship][:3]) + \
      list(err[(y_test[err] == icat) & (yp[err] == idog)][:2]) + list(err[(y_test[err] == idog) & (yp[err] == icat)][:2])
x = torch.stack([test_data[i][0] for i in sel])
cams = gc(x); gc.remove()
fig, axes = plt.subplots(2, len(sel), figsize=(1.25 * len(sel), 3.2))
for c, i in enumerate(sel):
    col = "green" if yp[i] == y_test[i] else "red"
    axes[0, c].imshow(X_te[i]); axes[0, c].set_title(f"T:{classes[y_test[i]]}\nP:{classes[yp[i]]}", fontsize=7, color=col)
    axes[1, c].imshow(X_te[i]); axes[1, c].imshow(cams[c], cmap="jet", alpha=0.45)
for a in axes.flat: a.axis("off")
plt.suptitle("Grad-CAM (layer3) — plane/ship errors, plane/ship successes, cat/dog errors", fontsize=10)
plt.tight_layout(); savefig("gradcam_examples.png"); plt.show()
''')

md(r'''
### 10.4 Calibration and selective prediction (engineering safety)

A perception module should know when it does not know. We measure the **Expected Calibration Error** (ECE, 15 bins), fit a single
**temperature** $T$ on the *validation* logits (Guo et al., 2017), and choose a **confidence threshold on the validation set** that
yields a target accuracy on accepted predictions. The test set is then used only to report the resulting coverage/accuracy.
''')
code(r'''
def ece_score(probs, y, n_bins=15):
    c, p = probs.max(1), probs.argmax(1); acc = (p == y)
    bins = np.linspace(0, 1, n_bins + 1); e, rows = 0.0, []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (c > lo) & (c <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - c[m].mean()); rows.append((lo, hi, m.sum(), acc[m].mean(), c[m].mean()))
    return 100 * e, rows

def fit_temperature(logits, labels):
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=200)
    yt = torch.as_tensor(labels)
    def closure():
        opt.zero_grad(); loss = F.cross_entropy(logits / logT.exp(), yt); loss.backward(); return loss
    opt.step(closure)
    return float(logT.exp())

T = fit_temperature(val_logits[FINAL_KEY], y_val)
pv_raw, pv_T = F.softmax(val_logits[FINAL_KEY], 1).numpy(), F.softmax(val_logits[FINAL_KEY] / T, 1).numpy()
pt_raw, pt_T = probs_test, F.softmax(test_logits[FINAL_KEY] / T, 1).numpy()
ece_raw, rows_raw = ece_score(pt_raw, y_test); ece_T, rows_T = ece_score(pt_T, y_test)
nll = lambda p, y: float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())
cal_rows = [["Uncalibrated (T = 1)", f"{ece_raw:.2f}", f"{nll(pt_raw, y_test):.4f}"],
            [f"Temperature-scaled (T = {T:.3f}, fitted on val)", f"{ece_T:.2f}", f"{nll(pt_T, y_test):.4f}"]]
md_table(["Test-set calibration", "ECE (%)", "NLL"], cal_rows)
save_csv("calibration.csv", ["setting", "ece_percent", "nll"], cal_rows)

def threshold_for_target(p, y, target):
    c = p.max(1); order = np.argsort(-c); correct = (p.argmax(1) == y)[order]
    cum_acc = np.cumsum(correct) / np.arange(1, len(y) + 1)
    ok_k = np.where(cum_acc >= target)[0]
    return c[order][ok_k.max()] if len(ok_k) else 1.0

sel_rows = []
for target in (0.95, 0.97, 0.98, 0.99, 0.995):
    tau = threshold_for_target(pv_T, y_val, target)
    acc_mask = pt_T.max(1) >= tau
    sel_rows.append([f"{100*target:.1f} %", f"{tau:.4f}", f"{100*acc_mask.mean():.1f} %",
                     f"{100*(pt_T.argmax(1)[acc_mask] == y_test[acc_mask]).mean():.2f} %",
                     int((~acc_mask).sum())])
hdr = ["Target accuracy (val)", "Threshold τ (val)", "Test coverage", "Test accuracy on accepted", "Deferred to fallback"]
md_table(hdr, sel_rows)
save_csv("selective_prediction.csv", hdr, sel_rows)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for rows_, lab, col in [(rows_raw, f"T=1 (ECE {ece_raw:.2f}%)", "#e07b39"), (rows_T, f"T={T:.2f} (ECE {ece_T:.2f}%)", "#2e9e5b")]:
    axes[0].plot([r[4] for r in rows_], [r[3] for r in rows_], "o-", color=col, label=lab)
axes[0].plot([0, 1], [0, 1], "k--", lw=0.8); axes[0].set_xlabel("Mean confidence"); axes[0].set_ylabel("Accuracy")
axes[0].set_title("Reliability diagram (test)"); axes[0].legend()
axes[1].hist(pt_T.max(1)[ok], bins=40, alpha=0.7, label="correct", color="#2e9e5b", density=True)
axes[1].hist(pt_T.max(1)[err], bins=40, alpha=0.7, label="wrong", color="#d62728", density=True)
axes[1].set_title("Confidence of correct vs wrong predictions"); axes[1].set_xlabel("max softmax (T-scaled)"); axes[1].legend()
c = pt_T.max(1); order = np.argsort(-c); corr = (pt_T.argmax(1) == y_test)[order]
cov = np.arange(1, len(c) + 1) / len(c); risk = 1 - np.cumsum(corr) / np.arange(1, len(c) + 1)
axes[2].plot(cov, 100 * risk, color="#3b82c4"); axes[2].set_xlabel("Coverage (fraction of images accepted)")
axes[2].set_ylabel("Error rate on accepted (%)"); axes[2].set_title("Risk–coverage curve (test)")
plt.tight_layout(); savefig("calibration_selective_prediction.png"); plt.show()
''')

md(r'''
### 10.5 Robustness to realistic image degradations

Embedded cameras produce sensor noise, defocus blur and exposure changes that CIFAR-10 does not contain. The two models trained with
augmentation are evaluated on a fixed random subset of 2,000 test images under synthetic corruptions (fixed seeds). This is a
stress test of the frozen models, not a tuning step.
''')
code(r'''
rng = np.random.default_rng(SEED)
rob_idx = np.sort(rng.choice(len(X_te), 2000, replace=False))
X_rob = torch.from_numpy(X_te[rob_idx]).float().permute(0, 3, 1, 2) / 255.; y_rob = y_te[rob_idx]
g = torch.Generator().manual_seed(SEED)
noise1, noise2 = torch.randn(X_rob.shape, generator=g), torch.randn(X_rob.shape, generator=g)
CORR = {
    "clean": lambda x: x,
    "Gaussian noise σ=0.04": lambda x: (x + 0.04 * noise1).clamp(0, 1),
    "Gaussian noise σ=0.08": lambda x: (x + 0.08 * noise2).clamp(0, 1),
    "Blur σ=0.8": lambda x: TF.gaussian_blur(x, 3, 0.8),
    "Blur σ=1.5": lambda x: TF.gaussian_blur(x, 5, 1.5),
    "Under-exposed ×0.5": lambda x: x * 0.5,
    "Over-exposed ×1.6": lambda x: (x * 1.6).clamp(0, 1),
    "Low contrast ×0.4": lambda x: TF.adjust_contrast(x, 0.4),
}
normalize = transforms.Normalize(mean, std)
ROB_KEYS = [k for k in ["custom_improved", "resnet18_scratch", "resnet18"] if k in loaded]
rob = {k: {} for k in ROB_KEYS}
with torch.no_grad():
    for name, fn in CORR.items():
        xc = normalize(fn(X_rob))
        for k in ROB_KEYS:
            p = torch.cat([loaded[k](xc[i:i + 250].to(device)).argmax(1).cpu() for i in range(0, len(xc), 250)]).numpy()
            rob[k][name] = 100 * (p == y_rob).mean()
rows = [[n] + [f"{rob[k][n]:.2f}" for k in ROB_KEYS] for n in CORR]
md_table(["Condition"] + [EXP[k][0] for k in ROB_KEYS], rows)
save_csv("robustness.csv", ["condition"] + ROB_KEYS, rows)

fig = plt.figure(figsize=(15, 4.2))
ax = fig.add_axes([0.05, 0.12, 0.5, 0.75]); w = 0.8 / len(ROB_KEYS)
for i, k in enumerate(ROB_KEYS):
    ax.bar(np.arange(len(CORR)) + (i - len(ROB_KEYS) / 2 + 0.5) * w, [rob[k][n] for n in CORR], w, label=EXP[k][0], color=PALETTE[k])
ax.set_xticks(range(len(CORR))); ax.set_xticklabels(list(CORR), rotation=35, ha="right", fontsize=8)
ax.set_ylabel("Accuracy on 2,000 test images (%)"); ax.set_title("Robustness to image degradations"); ax.legend(fontsize=8)
for j, (name, fn) in enumerate(CORR.items()):
    a = fig.add_axes([0.58 + (j % 4) * 0.105, 0.52 - (j // 4) * 0.42, 0.095, 0.36])
    a.imshow(fn(X_rob[5:6])[0].permute(1, 2, 0).numpy()); a.axis("off"); a.set_title(name, fontsize=7)
savefig("robustness.png"); plt.show()
''')

md(r'''
## 11. Inference demo on unseen images (D8)

`predict()` is the deployable inference path: raw `uint8` RGB image → normalisation with the stored training statistics →
frozen ResNet-18 → temperature-scaled probabilities → label, or **"UNCERTAIN → fallback"** when confidence is below the
validation-selected threshold for 99 % target accuracy. The same logic is packaged in `predict.py` for the command line.
''')
code(r'''
TAU_99 = threshold_for_target(pv_T, y_val, 0.99)
with open(os.path.join(LOG_DIR, "deployment_config.json"), "w") as f:
    json.dump({"model": EXP[FINAL_KEY][2], "mean": mean, "std": std, "temperature": T,
               "threshold_99": float(TAU_99), "classes": classes}, f, indent=2)

@torch.no_grad()
def predict(img_uint8, model=final_model, k=3):
    x = normalize(torch.from_numpy(np.ascontiguousarray(img_uint8)).float().permute(2, 0, 1) / 255.).unsqueeze(0)
    p = F.softmax(model(x.to(device)).cpu() / T, 1)[0].numpy()
    top = np.argsort(-p)[:k]
    label = classes[top[0]] if p[top[0]] >= TAU_99 else "UNCERTAIN → fallback"
    return label, [(classes[i], float(p[i])) for i in top]

rng = np.random.default_rng(2026)
demo_idx = rng.choice(len(X_te), 12, replace=False)
fig, axes = plt.subplots(3, 8, figsize=(16, 6), gridspec_kw={"width_ratios": [1, 1.3] * 4})
for n, i in enumerate(demo_idx):
    label, top = predict(X_te[i])
    ai, ab = axes[n // 4, 2 * (n % 4)], axes[n // 4, 2 * (n % 4) + 1]
    ai.imshow(X_te[i]); ai.axis("off")
    col = "green" if label == classes[y_te[i]] else ("darkorange" if label.startswith("UNC") else "red")
    ai.set_title(f"true: {classes[y_te[i]]}\nout: {label}", fontsize=8, color=col)
    ab.barh([t[0] for t in top][::-1], [t[1] for t in top][::-1], color="#3b82c4"); ab.set_xlim(0, 1)
    ab.tick_params(labelsize=7); ab.axvline(TAU_99, color="k", ls=":", lw=0.8)
plt.suptitle(f"Demo: 12 random unseen test images — top-3 probabilities (dotted line = threshold τ = {TAU_99:.3f})")
plt.tight_layout(); savefig("demo_predictions.png"); plt.show()

with open(os.path.join(TAB_DIR, "test_predictions_final_model.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["test_index", "true", "pred", "confidence_T", "correct", "near_duplicate_candidate"])
    nd = set(near_dup_test.tolist())
    for i in range(len(y_test)):
        w.writerow([i, classes[y_test[i]], classes[pt_T[i].argmax()], f"{pt_T[i].max():.4f}", int(yp[i] == y_test[i]), int(i in nd)])
print("Saved results/tables/test_predictions_final_model.csv and results/logs/deployment_config.json")
''')

md(r'''
## 12. Engineering reflection and conclusions

REFLECTION_PLACEHOLDER
''')
