---
title: "D2 — Dataset Card and Exploratory-Analysis Package"
subtitle: "CIFAR-10 for low-resolution object recognition · AI4201 Track A"
---

All numbers and figures in this card are produced by sections 2–4 of `AI4201_Project.ipynb`. The figures are in
`results/figures/` and the tables in `results/tables/`.

## 1. Dataset card

| Field | Value |
|---|---|
| Name / version | CIFAR-10, python version (`cifar-10-python.tar.gz`, 163 MB) |
| Creators / source | A. Krizhevsky, V. Nair, G. Hinton, University of Toronto: <https://www.cs.toronto.edu/~kriz/cifar.html> |
| Access | `torchvision.datasets.CIFAR10(root="./data", download=True)` downloads and checksums the archive |
| Licence / usage | Freely available for research and teaching. Cite Krizhevsky (2009). **The data are not redistributed in this submission.** |
| Composition | 60,000 RGB images: 50,000 official training images and 10,000 official test images |
| Sensor / format | Natural photographs downsampled to **32 × 32 px**, 3 channels, `uint8` in [0, 255] |
| Classes | 10, mutually exclusive, one label per image, exactly 6,000 per class |
| Collection | Subset of the *80 Million Tiny Images* web collection, labelled by paid student annotators |
| Intended use here | Benchmark for low-resolution object recognition by a CPU-constrained robot perception module |
| Out of scope | Safety certification, people or face recognition, any class outside the 10 listed |

## 2. Label definitions

| ID | Label | Definition (from the dataset authors) and notes |
|---|---|---|
| 0 | plane | Airplanes of all kinds, usually against sky or runway |
| 1 | car | Automobiles: sedans, SUVs, etc. **Excludes pickup trucks** |
| 2 | bird | Any bird species |
| 3 | cat | Domestic cats |
| 4 | deer | Deer, often in grass or forest |
| 5 | dog | Domestic dogs of all breeds |
| 6 | frog | Frogs and toads |
| 7 | horse | Horses |
| 8 | ship | Ships and boats, usually on water |
| 9 | truck | Big trucks only. **Excludes pickup trucks** (in neither *car* nor *truck*) |

## 3. Split plan

| Subset | Source | Images | Per class | Use |
|---|---|---|---|---|
| Train | Official train, random permutation (seed 42) | 45,000 | 4,468–4,529 | Fit weights and preprocessing statistics |
| Validation | Official train, remainder | 5,000 | 471–532 | Model selection, hyperparameters, checkpointing, temperature and threshold fitting |
| Test | Official test | 10,000 | 1,000 | Used once, after the design is frozen |

The split is generated with `torch.utils.data.random_split(..., generator=torch.Generator().manual_seed(42))`.
The same indices are reused for the plain and the augmented training datasets (this is asserted in the notebook).
The classes are close to balanced in every split; the exact counts are in `results/tables/class_distribution.csv`.

## 4. Exploratory analysis (figures)

* `class_distribution.png`: class counts in the train, validation and test splits.
* `sample_images.png`: 8 random training images per class. They vary widely within each class in pose, scale,
  background, colour and occlusion.
* `eda_pixel_statistics.png`: per-channel intensity histograms of train and test (the two distributions are almost
  identical, so no covariate shift is expected) and the mean image of each class. The mean images show strong
  **context priors**: blue backgrounds for plane and ship, green or brown backgrounds for deer, frog and horse.
* `augmentation_examples.png`: the training-time augmentations applied to real images.

## 5. Integrity: missing, corrupt and problem cases

| Check | Result |
|---|---|
| Missing files / unreadable batches | none (`torchvision` MD5 checksum passes) |
| NaN values, wrong shape or dtype | none |
| Labels outside 0–9 | none |
| Constant (blank) images | none |
| Very low-contrast images (pixel σ < 10) | 1 (train). Valid but hard, so **kept** |

## 6. Preprocessing plan

1. `ToTensor`: converts `uint8` HWC [0, 255] to `float32` CHW [0, 1].
2. **No resizing.** The native 32 × 32 resolution is the deployment resolution. The ResNet stem is adapted to it instead
   of up-sampling the images.
3. `Normalize(mean, std)` per channel, with the statistics **fitted on the 45,000 training images only**:
   mean = (0.4917, 0.4823, 0.4467), std = (0.2471, 0.2435, 0.2616). The same constants are applied to validation, test and
   deployment inputs. They are stored in `results/logs/normalization_stats.json`.
4. Augmentation, applied to training data only (Experiments 3–5): `RandomCrop(32, padding=4)` and
   `RandomHorizontalFlip(0.5)`. Vertical flips, rotations and strong colour jitter are excluded because they produce
   physically implausible images.
5. Labels are integer-encoded 0–9 and consumed directly by `CrossEntropyLoss`.
6. For the PCA + logistic-regression baseline, `StandardScaler` and `PCA` are fitted on the training subset only.

## 7. Leakage checks

CIFAR-10 has no subject, machine or video identifiers, so the leakage risks are overlapping indices, exact duplicates
and near-duplicates.

| Check | Result |
|---|---|
| Index overlap train ∩ validation | 0 (asserted) |
| Exact duplicates (MD5 of pixels) within or across splits | 0 |
| Near-duplicate candidates (cosine similarity ≥ 0.985 of mean-centred 8×8 thumbnails), test → train | 53 (0.53 %), of which almost all share the label |
| Near-duplicate candidates, validation → train | 26 (0.52 %) |
| Preprocessing statistics fitted on train only | yes |
| Test set used for any tuning or selection | **no** |

The near-duplicates cannot be removed without changing the benchmark. Instead, the final report gives the test
accuracy **with and without** them (notebook §9.1), which shows the headline result is not inflated by memorisation.

## 8. Limitations

The images are curated, centred and well exposed, with no sensor noise, motion blur or occlusion of the kind a real
embedded camera produces (see the robustness study in notebook §10.5). At 32 × 32 px, the fine features that separate
cat from dog are near the limit of what the image can show. The images were collected from the web around 2008, so
they reflect that era's object appearance and photographic bias.

## 9. Reproducible data-loading code

Notebook §2 and §4. In short:

```python
full = torchvision.datasets.CIFAR10("./data", train=True, download=True, transform=transforms.ToTensor())
train_subset, val_subset = random_split(full, [45000, 5000], generator=torch.Generator().manual_seed(42))
```
