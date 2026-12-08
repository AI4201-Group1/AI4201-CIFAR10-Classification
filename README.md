# AI4201 — Natural Object Recognition on CIFAR-10 with Custom CNNs and Transfer Learning

**Course:** AI4201 Machine Learning for Engineering · **Track:** A — Image Classification
**Program:** Bachelor of Mechatronics Engineering, Department of Computer Science and Artificial Intelligence
**Team:** Rawad Medhir · Mahmoud Salem · Hussain Munshi · Osama Albadi · Mohammed Alfaheid
**Repository:** https://github.com/AI4201-Group1/AI4201-CIFAR10-Classification
**Report:** [`docs/D7_Final_Technical_Report.pdf`](docs/D7_Final_Technical_Report.pdf) · **Slides:** [`docs/D8_Presentation.pptx`](docs/D8_Presentation.pptx)

## 1. Overview

The project is a controlled study of low-resolution (32×32) object recognition under a CPU-only compute budget:
majority and PCA + logistic-regression baselines → shallow CNN → deeper custom CNN (overfitting diagnosis) →
regularised and augmented CNN → ImageNet-pretrained ResNet-18 adapted to 32×32 inputs, plus a from-scratch ResNet-18
ablation.

| Item | Value |
|---|---|
| Dataset | CIFAR-10: 60,000 RGB images, 32×32 px, 10 balanced classes ([source](https://www.cs.toronto.edu/~kriz/cifar.html), not redistributed) |
| Split | 45,000 train / 5,000 validation (seed 42) / 10,000 held-out test |
| Final model | Adapted ResNet-18, ImageNet-pretrained (`checkpoints/best_resnet18.pth`) |
| **Test accuracy** | **93.50 %** (95 % CI 93.01–93.97) |
| **Test macro-F1** | **93.49 %** (95 % CI 93.01–93.95) |

## 2. Repository layout

```
AI4201_Project.ipynb            Final pipeline (D2–D6): data, EDA, leakage, baselines, models, diagnosis, test, error analysis, demo
CIFAR10_Classifier_v1.ipynb     Original training run with raw per-epoch logs (kept as training evidence)
predict.py                      Command-line inference (own images, demo, full test evaluation)
experiments/
  ablation_resnet18_scratch.py  Exp. 5: ResNet-18 from scratch, same recipe as Exp. 4
checkpoints/                    best_baseline.pth, best_main_no_aug.pth, best_custom_improved.pth,
                                best_resnet18.pth (final), best_resnet18_scratch.pth
results/
  figures/                      All report figures (PNG)
  tables/                       CSV/JSON metrics: model comparison, per-class metrics, confusion matrix,
                                leakage checks, diagnosis, calibration, robustness, McNemar tests, test predictions
  logs/                         Training histories, original training log, environment, normalisation stats,
                                deployment config (temperature + threshold)
docs/
  D1_Project_Proposal.md/.pdf
  D2_Dataset_Card.md/.pdf
  D7_Final_Technical_Report.md/.pdf
  D8_Presentation.pptx
  D9_Team_Contribution_and_Meeting_Log.md
  D9_Confidential_Peer_Assessment_Form.md/.pdf
tools/                          Notebook/deck builders; finalize.py = one-command rebuild of notebook, PDFs and slides
requirements.txt
```

`data/` is created on first run by `torchvision` and must not be submitted.

## 3. Setup

Requirements: Python 3.13 (3.10 or later should work), about 1 GB of disk space. No GPU is needed.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   |   source .venv/bin/activate  (Linux/macOS)
pip install -r requirements.txt
```

## 4. Reproducing the results

**Evaluate from the saved checkpoints (default, about 15 min on CPU):**

```bash
jupyter notebook AI4201_Project.ipynb      # then Kernel → Restart & Run All
# or headless:
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 AI4201_Project.ipynb
```

With `RUN_TRAINING = False` (the setting in §0), the notebook loads the five checkpoints and the logged training
histories, then regenerates every figure and table in `results/`.

**Retrain everything:** set `RUN_TRAINING = True` in §0 (about 5 h on a 6-core laptop CPU). The ablation alone can be
run with `python experiments/ablation_resnet18_scratch.py`.

Seeds: `SEED = 42` for Python, NumPy, PyTorch and the data split. The software versions and hardware are written to
`results/logs/environment.json`. CPU kernels are not bit-exact, so retraining can change accuracies by a few tenths of
a percent.

## 5. Inference

```bash
python predict.py --image my_photo.jpg           # any RGB image; resized to 32×32
python predict.py --demo 12                       # 12 random unseen test images
python predict.py --evaluate                      # full test set → 93.50 % accuracy
```

The output is the top-3 classes with temperature-scaled probabilities. When the confidence falls below the threshold
chosen on validation data (99 % target accuracy), the script reports `UNCERTAIN -> fallback` instead of a label.

## 6. Results summary

| Model | Best val acc % | Test acc % [95% CI] | Test macro-F1 % [95% CI] |
|---|---|---|---|
| Majority class | 9.42 | 10.00 [9.40, 10.57] | 1.82 [1.72, 1.91] |
| PCA(200) + LogReg | 41.70 | 40.66 [39.70, 41.65] | 40.29 [39.33, 41.26] |
| Exp 1 · BaselineCNN | 67.96 | 67.75 [66.87, 68.66] | 67.49 [66.59, 68.37] |
| Exp 2 · CustomDeepCNN (raw) | 82.68 | 81.80 [81.02, 82.57] | 81.86 [81.07, 82.59] |
| Exp 3 · CustomDeepCNN (improved) | 83.52 | 83.34 [82.62, 84.09] | 83.24 [82.52, 83.98] |
| Exp 4 · ResNet-18 pretrained | 93.64 | 93.50 [93.01, 93.97] | 93.49 [93.01, 93.95] |
| Exp 5 · ResNet-18 scratch (ablation) | 82.74 | 81.95 [81.16, 82.71] | 81.91 [81.16, 82.62] |

The full analysis is in `docs/D7_Final_Technical_Report.pdf`.

## 7. Academic integrity

External code and models are cited: PyTorch/Torchvision (ResNet-18 implementation and ImageNet weights) and
scikit-learn. AI assistance used in preparing the code and documents is declared in the report (Section 13,
"AI-assistance declaration"). The team checked and can explain every result.
