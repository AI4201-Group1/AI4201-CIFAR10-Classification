---
title: "D1 — Project Proposal"
subtitle: "Natural Object Recognition on CIFAR-10 Using Custom CNNs and Transfer Learning"
---

**Course:** AI4201 Machine Learning for Engineering · **Track:** A — Image Classification
**Team:** Rawad Medhir, Mahmoud Salem, Hussain Munshi, Osama Albadi, Mohammed Alfaheid

## 1. Problem statement and engineering motivation

Mechatronic platforms such as mobile robots, inspection and sorting cells, and small UAVs often see objects as **small,
low-resolution crops** from low-cost cameras, and must classify them on **CPU-class hardware**. The class decides the
next action: slow down for an animal, keep a safe distance from a vehicle, or route an item. We will build and evaluate an
image classifier that maps a 32×32 RGB crop to one of ten object classes. We will also measure *when* it is wrong
(per-class errors and calibrated confidence), so that a downstream controller can fall back to a safe behaviour.

* **Decision supported:** class-dependent behaviour of a robot perception and planning stack.
* **User:** the planning/control software and the engineer who validates it.
* **Target output:** one of {plane, car, bird, cat, deer, dog, frog, horse, ship, truck} plus a confidence value.

## 2. Dataset

**CIFAR-10** (Krizhevsky, 2009): 60,000 RGB images at 32×32 px, 10 balanced classes (6,000 per class). It is public,
free for research and education, and downloaded automatically by `torchvision`. **Split plan:** the official 50,000
training images are divided into 45,000 train and 5,000 validation images with seed 42. The official 10,000 test
images are held out and used once. Normalization statistics are fitted on the training subset only. We will check for
exact and near-duplicate leakage.

## 3. Chosen track, metrics and target

Track A (image classification). **Metrics:** accuracy, macro-F1, per-class precision/recall, and a confusion matrix.
We will also report calibration (ECE) and CPU latency, because these matter for deployment. **Target:** above 90 % test
accuracy within a CPU budget of no more than 10 epochs per model.

## 4. Proposed baselines

1. Majority-class predictor (the 10 % floor).
2. PCA + multinomial logistic regression on raw pixels (a linear, non-convolutional reference).
3. A shallow two-layer CNN (`BaselineCNN`), the simplest neural benchmark.

## 5. Planned neural architectures

* **CustomDeepCNN.** A VGG-style network built from scratch, with three convolutional blocks (64 → 128 → 256 filters,
  BatchNorm, ReLU, max-pooling) and an FC-512 classifier. We will first train it without regularisation to diagnose
  overfitting. Then we will add augmentation (random crop and horizontal flip), dropout, AdamW weight decay and a
  cosine learning-rate schedule.
* **Transfer learning.** An ImageNet-pretrained ResNet-18 with its stem adapted to 32×32 inputs (3×3/stride-1 conv,
  no max-pool) and a new 10-way head, fine-tuned end to end. A from-scratch ResNet-18 run will isolate the effect of
  pre-training.
* **Loss and optimisers:** cross-entropy with softmax output, using Adam, AdamW or SGD with momentum. The checkpoint
  with the best validation accuracy is kept.

## 6. Team roles

| Member | Role | Main responsibilities |
|---|---|---|
| Rawad Medhir | Modeling & Architecture Lead | Model design, training loop, tuning, checkpoints |
| Mahmoud Salem | Data & Preprocessing Lead | Data loading, split, normalization, EDA, augmentation, leakage checks |
| Hussain Munshi | Evaluation & Error Analysis Lead | Metrics, test protocol, confusion matrix, error analysis |
| Osama Albadi | Documentation & Report Lead | Report structure and writing, figures, references |
| Mohammed Alfaheid | Project Coordinator & QA Lead | Timeline, meetings, reproducibility, README, presentation |

## 7. Work plan

| Weeks | Milestone | Deliverable |
|---|---|---|
| 1–2 | Kick-off, environment, dataset download, proposal | D1 |
| 3–4 | EDA, split, normalization, leakage checks, data-loading code | D2 |
| 5 | Majority, logistic-regression and shallow-CNN baselines | D3 |
| 6–7 | CustomDeepCNN implementation, training and diagnosis | D4, D5 |
| 8–9 | Improvement experiments: regularisation/augmentation, transfer learning, ablation | D5 |
| 10 | Freeze the model; one-time test evaluation; error analysis | D6 |
| 11–12 | Technical report, slides, demo, contribution record | D7, D8, D9 |

**Risks and mitigation.** CPU-only training is slow. We will use short epoch budgets, best-checkpoint selection and
pretrained weights. Test-set leakage is prevented by a single-use test policy, with every tuning decision made on
validation data.
