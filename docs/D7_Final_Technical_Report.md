---
title: "Natural Object Recognition on CIFAR-10 Using Custom Convolutional Neural Networks and Transfer Learning"
---

::: titlepage
**AI4201 — Machine Learning for Engineering**

Department of Computer Science and Artificial Intelligence · Bachelor of Mechatronics Engineering

# Natural Object Recognition on CIFAR-10 Using Custom Convolutional Neural Networks and Transfer Learning

**Deliverable D7 — Final Technical Report**

Track A — Image Classification

| Student name | Student ID | Role |
|---|---|---|
| Rawad Medhir | 444001117 | Modeling & Architecture Lead |
| Mahmoud Salem | 444005727 | Data & Preprocessing Lead |
| Hussain Munshi | 444006258 | Evaluation & Error Analysis Lead |
| Osama Albadi | 44411596 | Documentation & Report Lead |
| Mohammed Alfaheid | 444004842 | Project Coordinator & QA Lead |

**Section:** 1 · **Semester:** Fall 2026 · **Instructor:** Muhammad Arif Syed Hamid · **Submission date:** 08 Dec 2026

**GitHub repository (code, notebook, trained models and all results):**
[https://github.com/AI4201-Group1/AI4201-CIFAR10-Classification](https://github.com/AI4201-Group1/AI4201-CIFAR10-Classification)
:::

# 2. Abstract

Mobile robots, inspection cells and drones often have to recognise objects that cover only a few dozen pixels,
using CPU-class hardware. We study ten-class object recognition on CIFAR-10 (60,000 RGB images, 32×32 px) under a
leak-free protocol: a seeded 45,000/5,000 train/validation split, normalisation fitted on the training images only, an
audit for exact and near-duplicate images, and a single evaluation on the 10,000-image held-out test set. We compare
seven models in a controlled progression. These are a majority-class predictor; PCA with logistic regression; a
shallow CNN; a deeper VGG-style CNN trained without and then with regularisation (augmentation, dropout, AdamW,
cosine learning rate); and ResNet-18 with its input stem redesigned for 32×32 images, trained both from ImageNet
weights and from scratch. All training ran on a laptop CPU. The pretrained, adapted ResNet-18 reached **93.50 % test
accuracy (95 % CI 93.01–93.97) and 93.49 % macro-F1**, against 40.66 % for the linear baseline and 83.34 % for the
best from-scratch custom CNN. Errors cluster in visually similar pairs: cat↔dog alone accounts for 23.8 % of them.
Temperature scaling reduces the calibration error from 2.16 % to 0.53 %. With a confidence threshold chosen on
validation data, the classifier accepts 79.2 % of test images at 99.1 % accuracy and passes the rest to a safe
fallback. Stress tests show that sensor noise and blur cut accuracy sharply. For engineers, benchmark accuracy is
therefore not enough for deployment: calibrated rejection, per-pair error budgets and validation on the target camera
are also needed.

**Keywords:** image classification, CNN, transfer learning, ResNet-18, calibration, embedded vision, mechatronics.

# 3. Problem and Engineering Motivation

**Decision supported.** A perception module on a mechatronic platform receives small crops of objects from a
detection stage or a low-cost camera. It must assign each crop to one of ten classes (plane, car, bird, cat, deer,
dog, frog, horse, ship, truck). The planner uses that class to choose an action, such as *slow down for an animal*,
*keep a safe distance from a vehicle*, or *log and ignore*. Formally, we learn
$f_\theta:\mathbb{R}^{3\times32\times32}\to\{1,\dots,10\}$, plus a confidence value that says when $f_\theta$ should not
be trusted.

**Engineering constraints.** (i) *Low resolution*: distant objects occupy few pixels, and 32×32 is a realistic proxy
for such crops. (ii) *Limited compute*: training and inference must fit a CPU budget, so model size and latency are
design variables. (iii) *Safety*: a misclassification propagates to actuation, so the structure of the errors and the
reliability of the confidence values matter as much as average accuracy. (iv) *Limited data* in industrial
practice, which makes transfer learning attractive.

**Related methods.** Before deep learning, image classification used hand-crafted descriptors (colour histograms,
HOG, SIFT bag-of-words) with a linear classifier or SVM. Such features capture global colour and edge statistics but
cannot learn task-specific part detectors, which is why our PCA + logistic-regression baseline (§5.1) is a useful
lower reference. Convolutional networks learn hierarchical, translation-equivariant features end to end, and VGG-style
stacks of 3×3 convolutions [9] became the standard design; BatchNorm [5] and dropout [6] made deeper models easier to
optimise and regularise. Residual networks [2] add identity shortcuts so that very deep models train reliably; on
CIFAR-10, He et al. report 6.43 % error (93.57 % accuracy) for a 110-layer ResNet trained for about 160 epochs on a
GPU. Transfer learning reuses ImageNet [10] features: early layers are generic and transfer well across tasks [21],
and better ImageNet models tend to transfer better [22]. For deployment, compact architectures such as MobileNets
[23] trade accuracy for compute. Calibration methods such as temperature scaling [17] and selective classification with
a reject option [24] make a classifier's confidence usable for decisions. Corruption benchmarks [20] show that
benchmark accuracy overestimates robustness. Our study combines these strands under a strict CPU budget at native
32×32 resolution, which most published CIFAR-10 results do not address.

**Success criteria** (fixed in the proposal, D1): more than 90 % test accuracy with no more than 10 CPU epochs per
model; macro-F1 within 1 point of accuracy (no neglected class); a documented failure analysis; and a calibrated
confidence that can trigger a fallback.

# 4. Dataset

**Source and composition.** We use CIFAR-10 [1]: 60,000 natural RGB images of 32×32 px with ten mutually exclusive,
human-annotated classes. The official split has 50,000 training and 10,000 test images, exactly 6,000 per class
(six animal and four vehicle classes). The dataset is public for research and teaching and is downloaded by
`torchvision`; we do not redistribute it. The full dataset card, label definitions and limitations are in D2
(`docs/D2_Dataset_Card.pdf`).

**Split.** The official training set was permuted with seed 42 into **45,000 train / 5,000 validation** images; the
official **10,000-image test set** was held out. Per-class counts are 4,468–4,529 (train), 471–532 (validation) and
1,000 (test), as shown in Figure 1. All tuning, checkpoint selection, temperature fitting and threshold selection used
the validation split only. The test set was evaluated after the design was frozen.

**Integrity and leakage audit.** We found no NaN values, constant images, wrong shapes or out-of-range labels; one
very low-contrast training image is valid and was kept. Indices do not overlap, and MD5 hashing found **no exact
duplicates** within or across splits. A near-duplicate search (cosine similarity of mean-centred 8×8 thumbnails ≥
0.985) flagged **53 test images (0.53 %)** and 26 validation images whose nearest training image is the same
photograph re-cropped or re-coloured (98 % share the label). These pairs are a known property of CIFAR-10 [15]. They
are reported rather than removed: test accuracy changes from 93.50 % to only 93.47 % when they are excluded (Table 2),
so the result is not driven by memorisation.

![](../results/figures/class_distribution.png){width=40%} ![](../results/figures/eda_pixel_statistics.png){width=58%}

::: caption
Figure 1. Class counts per split (left); per-channel intensity histograms and the mean training image of each class (right). The mean images show strong context priors: blue sky or water for plane and ship, green or brown backgrounds for deer, frog and horse.
:::

![Figure 2. Eight random training images per class, showing the variation within each class in pose, scale, background and occlusion.](../results/figures/sample_images.png){width=38%}

![Figure 3. Near-duplicate audit: distribution of each image's maximum cosine similarity to the training set (left) and the eight most similar test/train pairs (right).](../results/figures/leakage_near_duplicates.png){width=100%}

**Preprocessing.** Images are converted to tensors in [0, 1] and normalised per channel with statistics computed
**on the 45,000 training images only**: $\mu$ = (0.4917, 0.4823, 0.4467), $\sigma$ = (0.2471, 0.2435, 0.2616). The same
constants are used for validation, test and deployment. No resizing is applied, because the network is adapted to
the input resolution instead. Training-time augmentation (Experiments 3–5 only) consists of `RandomCrop(32,
padding=4)` and `RandomHorizontalFlip(0.5)`. Vertical flips and strong colour jitter were excluded because they
produce physically implausible images. The train and test intensity distributions overlap almost perfectly
(Figure 1, right), so we expect no covariate shift between splits.

![Figure 4. Training-time augmentation: each row shows an original image and six random crop-and-flip versions.](../results/figures/augmentation_examples.png){width=72%}

**Limitations.** The images are curated, centred and free of sensor noise, blur and occlusion. At 32×32, features such
as ear shape or snout length span only a few pixels. Section 9.4 quantifies the consequences.

# 5. Baseline and Method

## 5.1 Baselines

1. **Majority class**: the 10 % accuracy floor.
2. **PCA + multinomial logistic regression** on raw pixels. `StandardScaler` and PCA are fitted on the training
   subset; the number of components ∈ {50, 100, 200} and C ∈ {0.001, 0.01, 0.1} were selected on validation (best:
   200 components explaining 94.5 % of the variance, C = 0.1).
3. **BaselineCNN**: Conv(3→16)–ReLU–Pool–Conv(16→32)–ReLU–Pool–FC(2048→128)–ReLU–FC(128→10); 268,650 parameters.

The linear model reaches 41.7 % validation accuracy with a train/validation gap of under 1 point, so it is limited by
**bias, not variance**. Its per-class profile is the informative part. Its best validation F1 is on classes with a
distinctive global colour layout or silhouette (ship 0.53, horse 0.49, car 0.48, plane and truck 0.47). Its worst is on
animals that differ mainly in local shape (cat 0.29, deer 0.29, bird 0.33, dog 0.35). A linear map over pixel principal components cannot represent local, translation-invariant part detectors; this
is exactly the inductive bias that convolution and pooling provide, and the shallow CNN gains 27 points over the
linear model with only 0.27 M parameters (Figure 8 shows the per-class F1 of every model).

## 5.2 Main architectures

![Figure 5. Architectures of the three neural models, with output shapes. All models end with a 10-way linear layer, softmax and cross-entropy loss.](../results/figures/architecture_diagrams.png){width=100%}

**CustomDeepCNN** (2,659,402 parameters, 117 M multiply–accumulates (MACs) per image) is a VGG-style network [9].
Block 1 is [Conv3×3(64)–BN–ReLU]×2 followed by MaxPool; Block 2 is [Conv3×3(128)–BN–ReLU]×2 followed by MaxPool; Block 3
is Conv3×3(256)–BN–ReLU followed by MaxPool. These are followed by Flatten(4096), FC-512, ReLU, Dropout(*p*) and
FC-10. Channels double as the spatial size halves (32→16→8→4), which keeps the compute per stage roughly constant.
BatchNorm [5] stabilises optimisation at lr = 10⁻³. The FC-512 layer holds 2.1 M of the 2.66 M parameters, so it is
the main place where the network can memorise; this matters in §8.

**Adapted ResNet-18** (11,173,962 parameters, 555 M MACs ≈ 1.1 GFLOPs per image). The ImageNet ResNet-18 [2] stem (7×7
stride-2 convolution and 3×3 stride-2 max-pool) would shrink a 32×32 input to 8×8 before the first residual stage and
to 1×1 at layer4. We replaced `conv1` with a **3×3, stride-1** convolution, **removed the max-pool**, and replaced `fc`
with Linear(512→10). As a result, layer4 operates on 4×4 maps. Each BasicBlock computes
$y=\mathrm{ReLU}(\mathcal{F}(x)+W_s x)$; the identity or 1×1 shortcut gives a direct gradient path, so the 18 layers
train stably. In Experiment 4, `bn1` and `layer1`–`layer4` are initialised from Torchvision's ImageNet weights [10, 11]
(the new `conv1` and `fc` layers are random) and **all layers are fine-tuned**. Experiment 5 uses identical settings
but random initialisation, to isolate the effect of pre-training.

**Activations, output and loss.** ReLU is used in all hidden layers. The output layer gives 10 logits $z$, converted
to probabilities by softmax $\hat p_k=e^{z_k}/\sum_j e^{z_j}$. All models minimise the mean cross-entropy
$\mathcal{L}=-\frac1N\sum_n\log\hat p_{n,t_n}$, plus weight decay where used. The full forward-pass equations are in
Appendix A.

# 6. Experimental Setup

*Table 1. Training configuration. All runs use batch size 128, cross-entropy loss, PyTorch default (Kaiming-uniform)
initialisation for randomly initialised layers, and keep the checkpoint with the best validation accuracy.*

| | Exp 1 Baseline | Exp 2 Custom (raw) | Exp 3 Custom (improved) | Exp 4 ResNet-18 pretrained | Exp 5 ResNet-18 scratch |
|---|---|---|---|---|---|
| Optimiser | Adam [8] | Adam | AdamW [7] | SGD, momentum 0.9 | SGD, momentum 0.9 |
| Learning rate / schedule | 10⁻³, constant | 10⁻³, constant | 10⁻³, cosine [14] | 10⁻², cosine | 10⁻², cosine |
| Weight decay | 0 | 0 | 10⁻⁴ (decoupled) | 5×10⁻⁴ | 5×10⁻⁴ |
| Dropout | — | 0 | 0.4 | — | — |
| Augmentation | none | none | crop + flip | crop + flip | crop + flip |
| Epochs | 5 | 8 | 10 | 8 | 8 |

**Hardware and software.** AMD Ryzen 5 5600H CPU (6 cores / 12 threads), 15.4 GB RAM, no GPU; Windows 11; Python
3.13.5, PyTorch 2.15.0, Torchvision 0.29.2, scikit-learn 1.9.1, NumPy 2.4.4. **Seeds:** 42 for Python, NumPy, PyTorch
and the split. CPU kernels are not bit-exact, so a retrain can differ by a few tenths of a point. **Stopping
criterion:** a fixed epoch budget (set by CPU time) with best-validation checkpointing, which acts as early stopping.
**Metrics:** accuracy, macro-F1, per-class precision/recall/F1, the confusion matrix, 95 % bootstrap confidence
intervals (2,000 resamples), exact McNemar tests for paired model comparisons, expected calibration error (ECE, 15
bins), and CPU latency at batch size 1.

# 7. Results

*Table 2. All models on the held-out test set (10,000 images). Model selection used validation accuracy only.
Latency is the median of 200 single-image CPU forward passes.*

| Model | Params | MACs/img | Size | CPU latency | Train time | Best val acc | **Test acc [95 % CI]** | Test macro-F1 | Test acc, near-dups removed |
|---|---|---|---|---|---|---|---|---|---|
| Majority class | — | — | — | — | — | 9.42 | 10.00 [9.40, 10.57] | 1.82 | — |
| PCA(200) + LogReg | 2 k (+PCA) | — | — | — | 3.5 min | 41.70 | 40.66 [39.70, 41.65] | 40.29 | — |
| Exp 1 BaselineCNN | 0.27 M | 1.9 M | 1.1 MB | 0.2 ms | 1.5 min | 67.96 | 67.75 [66.87, 68.66] | 67.49 | 67.64 |
| Exp 2 Custom (raw) | 2.66 M | 117 M | 10.7 MB | 2.1 ms | 27.5 min | 82.68 | 81.80 [81.02, 82.57] | 81.86 | 81.72 |
| Exp 3 Custom (improved) | 2.66 M | 117 M | 10.7 MB | 2.1 ms | 35.4 min | 83.52 | 83.34 [82.62, 84.09] | 83.24 | 83.27 |
| Exp 5 ResNet-18 scratch | 11.17 M | 555 M | 44.8 MB | 9.2 ms | 115.5 min | 82.74 | 81.95 [81.16, 82.71] | 81.91 | 81.87 |
| **Exp 4 ResNet-18 pretrained** | 11.17 M | 555 M | 44.8 MB | 9.3 ms | 114.6 min | **93.64** | **93.50 [93.01, 93.97]** | **93.49** | **93.47** |

The final model meets every success criterion. Its test accuracy (93.50 %) agrees with its validation estimate
(93.64 %), so model selection did not overfit the validation set. Macro-F1 (93.49 %) is essentially equal to
accuracy, so no class is neglected. All confidence intervals of adjacent models are disjoint, and every step of the
progression is significant under McNemar's test (Appendix Table B2).

![Figure 6. Learning behaviour of all runs: validation accuracy, train–validation gap, and validation loss per epoch.](../results/figures/learning_curves_comparison.png){width=100%}

*Table 3. Per-class test metrics of the final model (support = 1,000 each).*

| | plane | car | bird | cat | deer | dog | frog | horse | ship | truck |
|---|---|---|---|---|---|---|---|---|---|---|
| Precision | .944 | .972 | .930 | .863 | .920 | .883 | .963 | .966 | .952 | .956 |
| Recall | .951 | .966 | .928 | .854 | .956 | .870 | .955 | .948 | .961 | .961 |
| F1 | .948 | **.969** | .929 | *.858* | .938 | *.877* | .959 | .957 | .957 | .959 |

![Figure 7. Confusion matrix of the final model on the test set: counts (left) and row-normalised recall (right).](../results/figures/confusion_matrix.png){width=88%}

![Figure 8. Per-class test F1 of every model. The linear baseline does relatively well on colour-distinctive classes (ship, plane, truck) and fails on shape-defined animals; cat is the hardest class for every model, and cat, bird, dog and deer are the four hardest classes for every CNN.](../results/figures/per_class_f1_comparison.png){width=100%}

# 8. Diagnosis and Improvements

*Table 4. Diagnostics computed from the learning curves (gap = train − validation accuracy, percentage points).*

| Run | Final train acc | Best val acc (epoch) | Gap at end | Val-loss increases | Diagnosis |
|---|---|---|---|---|---|
| Exp 1 Baseline | 70.78 | 67.96 (5) | 2.8 | 0 / 4 | **Underfitting**: train and validation both low; capacity-limited |
| Exp 2 Custom (raw) | 92.54 | 82.68 (8) | 9.9 (max 11.9 at epoch 7) | 2 / 7 | **Overfitting** and **unstable validation** |
| Exp 3 Custom (improved) | 82.73 | 83.52 (10) | −0.8 | 1 / 9 | Gap closed; **not converged** in 10 epochs |
| Exp 5 ResNet-18 scratch | 83.85 | 82.74 (8) | 1.1 | 0 / 7 | Same recipe, random init: converges more slowly; still improving at the last epoch |
| Exp 4 ResNet-18 pretrained | 97.73 | 93.64 (8) | 4.1 | 0 / 7 | Healthy: monotone validation loss, moderate gap |

**Problem 1: underfitting of the baseline (Exp 1).** Two convolutional layers with 48 filters in total, and a receptive
field of at most about 10×10 px, cannot represent part-level features. Training and validation accuracy rise together
and plateau near 70 %. *Remedy:* add depth, width and BatchNorm (Exp 2), which gives +14.05 points on test
(McNemar p < 10⁻¹⁰⁰).

**Problem 2: overfitting (Exp 2).** Training accuracy climbs to 92.5 % while validation accuracy stalls around 78–83 %;
the gap widens to 11.9 points. Validation loss reaches its minimum at epoch 6 and then rises.
*Cause:* the 2.1 M-parameter FC layer, trained without regularisation or input variability, memorises
position-specific cues.

**Problem 3: unstable validation (Exp 2).** Validation accuracy swings between neighbouring epochs (82.5 → 78.9 → 82.7 %)
and validation loss rises in 2 of 7 epochs. This comes from a constant learning rate of 10⁻³ in a sharp,
overfitted region of the loss surface.

**Improvement 1: augmentation + Dropout(0.4) + AdamW + cosine schedule (Exp 3), targeting Problems 2 and 3.** Each
change addresses a cause: random crops and flips remove position and orientation cues; dropout breaks co-adaptation in
the FC layer; decoupled weight decay limits weight growth; and the cosine schedule removes late-epoch oscillation.
*Evidence:* the gap fell from 9.9 to −0.8 points (validation is slightly above training because dropout and
augmentation are active only during training), and validation loss fell almost monotonically. However, accuracy rose
only **+0.84 points on validation and +1.54 on test**. That gain is statistically significant (p = 4.5×10⁻⁵) but
small. **Verdict: it helped generalisation but barely raised accuracy.** The curves (Figure 6) explain why: validation
accuracy was still rising at epoch 10, so the regularised model was under-trained. Within this CPU budget, regularising
turned a variance problem into a convergence problem.

**Improvement 2: transfer learning with a resolution-aware ResNet-18 (Exp 4), targeting the representation and
convergence ceiling.** Pretrained filters (edges, textures, parts) need far fewer epochs than learning from scratch.
Validation accuracy is already 82.2 % after one epoch, roughly where the custom CNN finished. *Evidence:* +10.16
points on test over Exp 3 (p < 10⁻¹⁰⁰), with monotone validation loss and a moderate 4.1-point gap.
**Verdict: largest gain.**

**Ablation: is it the architecture or the pre-training? (Exp 5).** Exp 4 changes architecture, initialisation and
optimiser together. Exp 5 retrains the identical ResNet-18 recipe from random initialisation. It reaches 82.74 % validation and **81.95 % test accuracy**: -1.39 points against the improved custom CNN (McNemar p = 3.86e-05) and 11.55 points below the pretrained model (p = 1.93e-209). Within the same 8-epoch CPU budget the deeper residual architecture alone therefore gives **no reliable gain** over the custom CNN, so essentially the whole 10.16-point improvement of Exp 4 over Exp 3 is due to **ImageNet pre-training**. After one epoch the scratch model has 54.1 % validation accuracy against 82.2 % for the pretrained one: pre-training mainly buys *convergence speed*. With a longer schedule an 11 M-parameter ResNet trained from scratch would be expected to overtake the 2.7 M-parameter custom CNN, so this conclusion is specific to the compute budget. **Verdict: pre-training helped; the architecture alone did not, at this budget.**

**What did not help or was not tried.** A longer schedule for Exp 2 would only deepen the overfitting (its best epoch
is limited by rising validation loss). We kept the stride-2 ImageNet stem out of all experiments: on 32×32 inputs it
would leave 1×1 maps at layer4, which is a known failure mode. Class weighting was unnecessary because the classes are
balanced (imbalance ratio ≤ 1.13 in every split).

# 9. Error Analysis

The final model makes 650 errors on 10,000 test images. They are highly structured: **animal→animal confusions make
up 68.5 %** (445), vehicle→vehicle 20.3 % (132), and only **11.2 %** (73) cross between the two super-categories. The
mean confidence is 0.972 on correct predictions and 0.739 on errors.

![](../results/figures/error_analysis_examples.png){width=84%}

![Figure 9. Top: random successes, the most confident failures, and the most ambiguous failures (true label T, prediction P, confidence). Bottom: Grad-CAM on layer3 for plane/ship errors, plane/ship successes, and cat/dog errors.](../results/figures/gradcam_examples.png){width=100%}

**9.1 Cat↔dog (155 errors, 23.8 %).** 77 cats are predicted as dogs and 78 dogs as cats. The near-perfect symmetry
means the model has no bias toward either class; it lacks the information to separate them in these images. The
cues that distinguish the species (ear shape, snout length, eye geometry) span 1–3 px at 32×32. Both species appear
in similar poses and indoor settings, and dog breeds vary a great deal. Cat and dog have the lowest F1 (.858, .877);
they lower macro-F1 by about 1.7 points relative to the mean of the other eight classes (0.952). In the Grad-CAM
maps, the cat/dog errors focus on the face or body rather than the background, so these are **resolution-limited,
not shortcut, errors**.

![Figure 10. Representative errors from the three dominant confusion pairs: cat↔dog (top), car↔truck (middle), plane↔ship (bottom).](../results/figures/error_pairs.png){width=88%}

**9.2 Vehicle shape ambiguity: car↔truck (24 + 18).** The misclassified cars are mostly boxy vans, SUVs and
pickup-like vehicles. The dataset definition puts pickups in neither class, so the boundary between the two classes
is genuinely blurry.

**9.3 Background bias: plane↔ship (23 + 23), frog→cat (15).** Both plane and ship images are dominated by uniform blue
regions (Figure 1, right). In several plane↔ship errors, the Grad-CAM heat spreads over sky, water or the horizon rather than the object. The correct cases are mixed, so this is suggestive rather than conclusive evidence of partial **shortcut learning** from context, consistent with the class-mean images. Frogs on non-green, indoor backgrounds are likewise sometimes called *cat*.

**9.4 Confident errors and label noise.** Some errors are made with confidence ≈ 1.00. Several of them are arguably
*label* errors in the test set: for example, test image #2405 is labelled *cat* but shows a green frog. CIFAR-10 is
known to contain a small number of such errors [16]. Such cases set a floor on achievable test accuracy, and confident
errors cannot be caught by any confidence threshold.

**9.5 Calibration and selective prediction.** The raw softmax is slightly over-confident (ECE 2.16 %, fitted
temperature T = 1.347 > 1). Temperature scaling fitted on the **validation** logits [17] reduces the test ECE to
**0.53 %** and the NLL from 0.206 to 0.193 without changing any prediction. We then chose a confidence threshold on
validation for a target accuracy of 99 % (τ = 0.929). On the test set this threshold **accepts 79.2 % of images at
99.13 % accuracy** and defers 2,084 images to a fallback. Lower targets trade safety for coverage: 97 % → 91.5 %
coverage; 95 % → 97.3 % coverage.

![Figure 11. Reliability diagram, confidence of correct vs wrong predictions, and risk–coverage curve (test set; threshold chosen on validation).](../results/figures/calibration_selective_prediction.png){width=100%}

**9.6 Robustness to camera degradations** (2,000 fixed test images). *Table 5. Accuracy (%) under synthetic
corruptions (examples in Figure 12).*

| Model | Clean | Noise σ=.04 | Noise σ=.08 | Blur σ=0.8 | Blur σ=1.5 | Dark ×0.5 | Bright ×1.6 | Low contrast |
|---|---|---|---|---|---|---|---|---|
| Custom (improved) | 82.0 | 68.2 | 36.3 | 59.8 | **32.4** | 77.3 | 76.5 | 65.3 |
| ResNet-18 scratch | 81.2 | 76.7 | 53.1 | 65.5 | 36.8 | 73.5 | 75.4 | 60.3 |
| ResNet-18 pretrained | **93.3** | **79.5** | **47.8** | **73.3** | 22.7 | **91.6** | **89.4** | **86.6** |

Exposure and contrast changes are tolerated, but **mild sensor noise costs 14 points and strong blur drops ResNet-18
to 22.7 %**, below the much smaller custom CNN. Our interpretation is that ResNet-18 relies heavily on high-frequency
texture that blur removes, which matches the known texture bias of ImageNet-trained CNNs [18]. A benchmark score of
93.5 % is therefore *not* a field estimate.

![Figure 12. Robustness of the augmented models to camera-like degradations (left) and an example image under each condition (right).](../results/figures/robustness.png){width=100%}

**9.7 Engineering risk.** (1) *Severity is not uniform.* Cat↔dog is low-risk for a robot (both mean "small animal,
slow down"); car↔truck matters for a driver-assistance module (different dynamics and following distances);
plane↔ship would be critical for a surveillance platform. Error budgets should be set per class pair and weighted by
consequence. (2) *Context dependence* means unfamiliar backgrounds (fog, snow, industrial lighting) can cause
systematic failures that do not appear in benchmark metrics. (3) *Resolution is a system parameter*: the optics and
detector must deliver enough pixels on the target for the distinctions that matter. (4) *Low-confidence predictions
must not be acted on directly*; the calibrated threshold above provides a tested mechanism for this.

# 10. Discussion

**Strengths.** The protocol is rigorous: a seeded, leak-free split; training-only preprocessing statistics; a
near-duplicate audit; validation-only selection; a single test evaluation; confidence intervals; and paired
significance tests. Each experiment changes a well-defined factor, and the ablation separates pre-training from
architecture. We reached 93.5 % in 8 CPU epochs, with balanced per-class performance, interpretable failures, and a
calibrated reject option for safe operation.

**Weaknesses.** (i) Each configuration was run once (seed 42) because of CPU time. The CIs capture test-sampling
uncertainty but not training variance. (ii) The training schedules are short (5–10 epochs, against the usual
100–200), so the custom CNN is under-trained, and comparisons partly reflect convergence speed. (iii) Real-camera
robustness is weak (§9.6). (iv) CIFAR-10 is a curated benchmark, and the test labels themselves contain some noise.

**Computational cost.** Training time was dominated by ResNet-18 (≈ 115 min for 8 epochs): keeping layer1 at full
32×32 resolution costs 555 M MACs per image, 4.7× the custom CNN. Inference is cheap. At batch size 1 on the laptop
CPU, ResNet-18 takes 9.3 ms per image and the custom CNN 2.1 ms.

**Practical feasibility.** A Raspberry-Pi- or Jetson-class board can run ResNet-18 in real time, especially after
INT8 quantisation (about 11 MB) and export to ONNX Runtime or TensorRT. A microcontroller cannot hold the 45 MB
FP32 model; there the 10.7 MB custom CNN, pruned and quantised to about 2.7 MB and ideally distilled from ResNet-18,
is the realistic choice, at a cost of about 10 accuracy points today. The right model therefore depends on the
platform, and the calibrated fallback is required in both cases.

# 11. Conclusion

**What worked.** Transfer learning with a resolution-aware stem gave 93.50 % test accuracy and 93.49 % macro-F1 within
the CPU budget. The leak-free protocol and audit show that the number is trustworthy, and temperature scaling with a
validation-chosen threshold turns the classifier into a component that knows when to defer (99.1 % accuracy on the
79 % of inputs it accepts). **What did not.** Regularisation fixed overfitting but gained little accuracy within 10
epochs. Cat↔dog confusion remains the dominant error, and noise and blur robustness is poor. **Next technical step.**
Train with noise, blur and exposure augmentation (or AugMix), evaluate on CIFAR-10-C and on images from the target
camera, and then compress (INT8, distillation into the custom CNN) for on-device latency and energy measurements.
Repeated seeds and longer GPU schedules would provide training-variance estimates.

# 12. Team Contribution Statement

| Member | Role | Accountable contributions |
|---|---|---|
| **Rawad Medhir** | Modeling & Architecture Lead | Designed BaselineCNN, CustomDeepCNN and the adapted ResNet-18; training loop and checkpointing; optimiser/scheduler choice; trained Exps 1–5; diagnosis study (§8). |
| **Mahmoud Salem** | Data & Preprocessing Lead | Data loading, seeded split, training-only normalisation, EDA, augmentation, integrity and near-duplicate leakage audit; dataset card (D2); §4. |
| **Hussain Munshi** | Evaluation & Error Analysis Lead | Test protocol, metrics, bootstrap CIs, McNemar tests, confusion matrix, Grad-CAM, calibration, robustness study; §7, §9. |
| **Osama Albadi** | Documentation & Report Lead | Report structure and writing, figures and tables, references; abstract, §3, §10–11; PDF production. |
| **Mohammed Alfaheid** | Project Coordinator & QA Lead | Timeline and meetings; CPU benchmarking; reproducibility check from a clean environment; `README.md`, `requirements.txt`, `predict.py` demo; presentation coordination; D9. |

All members reviewed the full notebook and report and can explain the complete pipeline. Meeting minutes, individual
reflections and peer assessment are in D9.

**AI-assistance declaration.** In line with the course's academic-integrity rules, we declare that an AI assistant
(Anthropic Claude) was used to help write analysis code (leakage audit, calibration, robustness, Grad-CAM,
`predict.py`) and to draft and edit parts of this report. All code was run by the team, all numbers come from the
submitted notebook outputs, and the team checked every result. External code and models used: PyTorch/Torchvision
(ResNet-18 implementation and ImageNet weights) and scikit-learn.

# 13. References

[1] A. Krizhevsky, "Learning multiple layers of features from tiny images," Tech. Rep., Univ. of Toronto, 2009.
[2] K. He, X. Zhang, S. Ren, J. Sun, "Deep residual learning for image recognition," *CVPR*, 2016, pp. 770–778.
[3] A. Paszke *et al.*, "PyTorch: An imperative style, high-performance deep learning library," *NeurIPS*, 2019.
[4] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *JMLR*, vol. 12, pp. 2825–2830, 2011.
[5] S. Ioffe, C. Szegedy, "Batch normalization," *ICML*, 2015, pp. 448–456.
[6] N. Srivastava *et al.*, "Dropout: A simple way to prevent neural networks from overfitting," *JMLR*, vol. 15, pp. 1929–1958, 2014.
[7] I. Loshchilov, F. Hutter, "Decoupled weight decay regularization," *ICLR*, 2019.
[8] D. P. Kingma, J. Ba, "Adam: A method for stochastic optimization," *ICLR*, 2015.
[9] K. Simonyan, A. Zisserman, "Very deep convolutional networks for large-scale image recognition," *ICLR*, 2015.
[10] J. Deng *et al.*, "ImageNet: A large-scale hierarchical image database," *CVPR*, 2009.
[11] TorchVision maintainers, "TorchVision: PyTorch's computer vision library," 2016. Pretrained weights `ResNet18_Weights.IMAGENET1K_V1`.
[12] C. R. Harris *et al.*, "Array programming with NumPy," *Nature*, vol. 585, pp. 357–362, 2020.
[13] J. D. Hunter, "Matplotlib: A 2D graphics environment," *Comput. Sci. Eng.*, vol. 9, no. 3, pp. 90–95, 2007.
[14] I. Loshchilov, F. Hutter, "SGDR: Stochastic gradient descent with warm restarts," *ICLR*, 2017.
[15] B. Barz, J. Denzler, "Do we train on test data? Purging CIFAR of near-duplicates," *J. Imaging*, vol. 6, no. 6, 2020.
[16] C. G. Northcutt, A. Athalye, J. Mueller, "Pervasive label errors in test sets destabilize machine learning benchmarks," *NeurIPS Datasets and Benchmarks*, 2021.
[17] C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger, "On calibration of modern neural networks," *ICML*, 2017.
[18] R. Geirhos *et al.*, "ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness," *ICLR*, 2019.
[19] R. R. Selvaraju *et al.*, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," *ICCV*, 2017.
[20] D. Hendrycks, T. Dietterich, "Benchmarking neural network robustness to common corruptions and perturbations," *ICLR*, 2019.
[21] J. Yosinski, J. Clune, Y. Bengio, H. Lipson, "How transferable are features in deep neural networks?" *NeurIPS*, 2014.
[22] S. Kornblith, J. Shlens, Q. V. Le, "Do better ImageNet models transfer better?" *CVPR*, 2019.
[23] A. G. Howard *et al.*, "MobileNets: Efficient convolutional neural networks for mobile vision applications," arXiv:1704.04861, 2017.
[24] Y. Geifman, R. El-Yaniv, "Selective classification for deep neural networks," *NeurIPS*, 2017.

::: appendix

# Appendix A — Mathematical description of the forward flow

**Convolution** (stride *s*, padding *p*): $Y_{o,i,j}=b_o+\sum_{c=1}^{C_{in}}\sum_{u,v=0}^{k-1}W_{o,c,u,v}\,X_{c,\,si+u-p,\,sj+v-p}$; with
$k=3,s=1,p=1$ the spatial size is preserved. **Batch normalisation:** $\hat y=(y-\mu_\mathcal{B})/\sqrt{\sigma^2_\mathcal{B}+\epsilon}$,
$z=\gamma\hat y+\beta$ (running statistics at inference). **ReLU:** $\max(0,z)$. **Max-pool 2×2:**
$P_{c,i,j}=\max_{u,v\in\{0,1\}}Z_{c,2i+u,2j+v}$. **Dropout:** $h\odot m/(1-p)$ with $m_i\sim\mathrm{Bernoulli}(1-p)$ during
training, and the identity at inference.

**CustomDeepCNN:** $x\in\mathbb{R}^{3\times32\times32}\xrightarrow{B_1}\mathbb{R}^{64\times16\times16}\xrightarrow{B_2}\mathbb{R}^{128\times8\times8}
\xrightarrow{B_3}\mathbb{R}^{256\times4\times4}\xrightarrow{\text{flatten}}\mathbb{R}^{4096}\xrightarrow{\mathrm{ReLU}(W_1\cdot+b_1),\ \text{dropout}}\mathbb{R}^{512}
\xrightarrow{W_2\cdot+b_2}z\in\mathbb{R}^{10}$, where $B_\ell$ = (Conv–BN–ReLU)$^{n_\ell}$ followed by MaxPool, with $n=(2,2,1)$.

**Residual block:** $y=\mathrm{ReLU}\big(\mathrm{BN}(W_2*\mathrm{ReLU}(\mathrm{BN}(W_1*x)))+W_s x\big)$, where $W_s$ is the identity
or a 1×1 stride-2 projection. **Head:** global average pooling, then $z=W h+b$.

**Softmax and loss:** $\hat p_k=e^{z_k}/\sum_j e^{z_j}$; $\mathcal{L}=-\frac1N\sum_n\log\hat p_{n,t_n}+\frac\lambda2\lVert\theta\rVert^2$
(AdamW applies the decay in decoupled form). **Cosine schedule:** $\eta_t=\eta_{\min}+\frac12(\eta_{\max}-\eta_{\min})(1+\cos(\pi t/T_{\max}))$.
**Temperature scaling:** $\hat p=\mathrm{softmax}(z/T)$, with $T$ chosen to minimise the validation NLL.
**ECE** $=\sum_b\frac{|B_b|}{N}\,|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)|$.
**Metrics:** $\mathrm{Precision}_k=TP_k/(TP_k+FP_k)$, $\mathrm{Recall}_k=TP_k/(TP_k+FN_k)$, $F1_k$ is their harmonic mean,
and Macro-F1 $=\frac1{10}\sum_k F1_k$.

# Appendix B — Supplementary figures and tables

![Figure B1. Inference demo on 12 random unseen images, with the fallback threshold shown.](../results/figures/demo_predictions.png){width=100%}

*Table B1. Logistic-regression validation grid (accuracy %).* PCA 50: 37.1 / 37.4 / 37.4; PCA 100: 41.3 / 41.3 / 41.2;
PCA 200: 41.6 / 41.6 / **41.7** (C = 0.001 / 0.01 / 0.1).

*Table B2. McNemar tests on paired test predictions.* Exp 2 · CustomDeepCNN (raw) vs Exp 1 · BaselineCNN: 1956 vs 551 discordant, Δ = +14.05 pp, p = 2.72e-183; Exp 3 · CustomDeepCNN (improved) vs Exp 2 · CustomDeepCNN (raw): 781 vs 627 discordant, Δ = +1.54 pp, p = 4.48e-05; Exp 4 · ResNet-18 pretrained vs Exp 3 · CustomDeepCNN (improved): 1222 vs 206 discordant, Δ = +10.16 pp, p = 7.62e-176; Exp 4 · ResNet-18 pretrained vs Exp 5 · ResNet-18 scratch (ablation): 1359 vs 204 discordant, Δ = +11.55 pp, p = 1.93e-209; Exp 5 · ResNet-18 scratch (ablation) vs Exp 3 · CustomDeepCNN (improved): 494 vs 633 discordant, Δ = -1.39 pp, p = 3.86e-05.

*Table B3. Selective prediction (thresholds chosen on validation, reported on test).* Target 95 % → coverage 97.3 %,
accuracy 94.98 %; 97 % → 91.5 %, 96.89 %; 98 % → 86.1 %, 98.08 %; 99 % → 79.2 %, 99.13 %; 99.5 % → 72.2 %, 99.65 %.

Individual learning curves for each run: `results/figures/curve_*.png`. All tables in CSV: `results/tables/`.
:::
