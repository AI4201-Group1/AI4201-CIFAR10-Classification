DIAG = r'''
**Identified learning problems (evidence from the table and curves above)**

| # | Problem | Evidence | Run |
|---|---|---|---|
| P1 | **Underfitting** (insufficient capacity) | train ≈ val ≈ 68–71 %, both still rising slowly; tiny gap (2.8 pp) | Exp 1 |
| P2 | **Overfitting** | train acc 92.5 % vs val 82.7 %; gap widens to 11.9 pp (epoch 7); val loss minimum at epoch 6, then rises | Exp 2 |
| P3 | **Unstable validation** | val acc 82.5 → 78.9 → 82.7 % in epochs 6–8; val loss rises in 2 of 7 epochs under a constant LR | Exp 2 |
| P4 | **Slow convergence / representation ceiling** | after closing the gap, val acc is still rising at the last epoch (83.5 %) — under-trained within the CPU budget | Exp 3 |

**Improvement experiments and whether they helped**

| Experiment | Targets | Change in best val acc | Change in test acc (McNemar p) | Verdict |
|---|---|---|---|---|
| Exp 2 vs 1: depth + BatchNorm | P1 | +14.72 pp | +14.05 pp (p < 1e-100) | **helped** |
| Exp 3 vs 2: augmentation + Dropout(0.4) + AdamW + cosine LR | P2, P3 | +0.84 pp | +1.54 pp (p = 4.5e-5) | **helped generalisation** (gap 9.9 → −0.8 pp, smooth val loss) **but barely helped accuracy** in 10 epochs |
| Exp 4 vs 3: ImageNet-pretrained, 32×32-adapted ResNet-18 | P4 | +10.12 pp | +10.16 pp (p < 1e-100) | **largest gain** |
| Exp 5 (ablation): same ResNet-18 recipe from scratch | separates architecture from pre-training | {ABL_VAL_DELTA} pp vs Exp 3 | {ABL_TEST_DELTA} pp vs Exp 3 | {ABL_VERDICT} |

The negative gap of Exp 3 is expected: training accuracy is measured on augmented images with dropout active, which is harder
than the clean validation images. The decisions above were taken from validation accuracy and learning curves only; test-set
numbers are shown for completeness after the design was frozen (§9).
'''

REFL = r'''
**Reliability and safety.** The frozen ResNet-18 reaches 93.50 % test accuracy (95 % CI 93.01–93.97) and 93.49 % macro-F1, with
errors concentrated in semantically close pairs (cat↔dog alone 23.8 % of errors; only 11.2 % of errors cross the animal/vehicle
boundary). Severity depends on the pair, so error budgets should be specified per class pair. Temperature scaling (fitted on
validation) reduces ECE from 2.16 % to 0.53 %; a validation-chosen threshold accepts 79.2 % of test images at 99.13 % accuracy and
routes the rest to a fallback (`predict()` returns *UNCERTAIN → fallback*). Confident errors — some of them test-set label noise —
cannot be caught this way.

**Data limitations.** CIFAR-10 images are curated, centred and clean. Mild Gaussian noise (σ = 0.04) costs ResNet-18 ≈ 14 points and
strong blur reduces it to 22.7 % — below the smaller custom CNN — so benchmark accuracy is not a field estimate. Grad-CAM suggests
partial reliance on background (sky/water) in plane↔ship errors. 0.53 % of test images have near-duplicates in train; excluding them does
not change accuracy (93.47 %).

**Computation cost.** Training on a 6-core laptop CPU took 1.5 min (baseline) to ≈ 115 min (ResNet-18, 8 epochs). ResNet-18 costs
555 M MACs and 44.8 MB per model vs 117 M MACs / 10.7 MB for the custom CNN; single-image CPU latency is measured in §9.1.

**Deployment.** A Raspberry-Pi/Jetson-class board can run ResNet-18 in real time (especially after INT8 quantisation, ≈ 11 MB);
a microcontroller needs the compact CNN (pruned/quantised, ideally distilled from ResNet-18). In both cases the calibrated
reject option and per-pair error budgets are required, and the model must be re-validated on images from the target camera.

**Conclusion and next step.** Transfer learning with a resolution-aware stem was decisive under a CPU budget{ABL_CONCL};
regularisation fixed overfitting but needed more epochs to pay off. Next: noise/blur/exposure augmentation and evaluation on
CIFAR-10-C and on the robot's own camera, then INT8 quantisation and distillation for on-device latency measurements.
'''
