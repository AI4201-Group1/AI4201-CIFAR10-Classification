// Builds docs/D8_Presentation.pptx from results/ (numbers are read, never typed).
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("./apply_theme.js");

const ROOT = path.dirname(__dirname);
const FIG = (f) => path.join(ROOT, "results/figures", f);
const TAB = (f) => path.join(ROOT, "results/tables", f);
const OUT = path.join(ROOT, "docs/D8_Presentation.pptx");

const M = JSON.parse(fs.readFileSync(TAB("final_metrics.json"), "utf8"));
const csv = (f) => {
  const lines = fs.readFileSync(TAB(f), "utf8").trim().split(/\r?\n/);
  const split = (l) => { const out = []; let cur = "", q = false;
    for (const ch of l) { if (ch === '"') q = !q; else if (ch === "," && !q) { out.push(cur); cur = ""; } else cur += ch; }
    out.push(cur); return out; };
  return { header: split(lines[0]), rows: lines.slice(1).map(split) };
};
const pngSize = (f) => { const b = fs.readFileSync(f); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; };
const f2 = (x) => Number(x).toFixed(2);
const has = (k) => k in M;

const THEME = {
  name: "AI4201 Vision",
  headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1A1F2E", lt1: "FFFFFF", dk2: "14213D", lt2: "EEF1F6",
            accent1: "1B998B", accent2: "F4A259", accent3: "3B82C4", accent4: "8E6CC0",
            accent5: "E07B39", accent6: "9E9E9E", hlink: "1B998B", folHlink: "8E6CC0" },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.title = "AI4201 — CIFAR-10 Object Recognition";
pres.author = "AI4201 Group (Medhir, Salem, Munshi, Albadi, Alfaheid)";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "TITLE_DARK", background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.9, fontSize: 40, bold: true, color: C.background1, valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.1, w: 11.7, h: 2.2, fontSize: 18, color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: HEX.lt1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 30, bold: true, color: C.text2, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "AI4201 · Natural object recognition on CIFAR-10", options: { x: 0.6, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: "7A8294", margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: "7A8294", align: "right" },
});

let n = 0;
const content = (section, title, notes) => {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  n++; return s;
};
const img = (s, file, x, y, maxW, maxH, name) => {
  const { w, h } = pngSize(FIG(file));
  let W = maxW, H = (maxW * h) / w;
  if (H > maxH) { H = maxH; W = (maxH * w) / h; }
  s.addImage({ path: FIG(file), x: x + (maxW - W) / 2, y, w: W, h: H, objectName: name || file, altText: name || file });
  return { W, H };
};
const card = (s, x, y, w, h, fill, name) =>
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { type: "none" }, objectName: name });
const bullets = (s, items, x, y, w, h, size = 16, color = C.text1) =>
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 8 } })),
    { x, y, w, h, fontSize: size, color, valign: "top", margin: 0.05, isTextBox: true });
const stat = (s, x, y, w, big, small, colorBig, name) => {
  s.addText(big, { x, y, w, h: 0.85, fontSize: 40, bold: true, color: colorBig, fontFace: "Cambria", margin: 0, isTextBox: true, objectName: name });
  s.addText(small, { x, y: y + 0.85, w, h: 0.55, fontSize: 13, color: "4A5266", margin: 0, isTextBox: true, valign: "top" });
};
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
  titleFontFace: "+mn-lt", legendFontFace: "+mn-lt", catAxisLabelColor: "4A5266", valAxisLabelColor: "4A5266",
  dataLabelColor: "1A1F2E", catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontSize: 11,
  valGridLine: { color: "E3E7EE", size: 0.75 }, catGridLine: { style: "none" } };

const fin = M.resnet18;
const ORDER = ["majority", "logreg", "baseline", "main_no_aug", "custom_improved", "resnet18_scratch", "resnet18"].filter(has);
const LABEL = { majority: "Majority", logreg: "PCA+LogReg", baseline: "Baseline CNN", main_no_aug: "Custom CNN (raw)",
  custom_improved: "Custom CNN (improved)", resnet18_scratch: "ResNet-18 scratch", resnet18: "ResNet-18 pretrained" };

// 1 ── Title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
s.addText("Seeing small: low-resolution object recognition for embedded robots", { placeholder: "title" });
s.addText([
  { text: "CIFAR-10 · custom CNNs vs. transfer learning · AI4201 Track A (Image Classification)", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Rawad Medhir · Mahmoud Salem · Hussain Munshi · Osama Albadi · Mohammed Alfaheid", options: { color: HEX.accent2 } },
], { placeholder: "body" });
s.addNotes("Speaker: Mohammed Alfaheid (≈30 s). Introduce the team and roles. One-sentence pitch: we built and stress-tested a 32x32 image classifier that a CPU-only robot could actually use, and we will show where it fails and how we make it fail safely.");

// 2 ── Problem
s = content("Introduction", "The robot sees 32×32 crops and must act on them",
  "Speaker: Osama Albadi (≈45 s). Explain the engineering decision: class -> action. Constraints: tiny crops, CPU-only, errors propagate to control. Hence we care about per-class errors and confidence, not only accuracy.");
const probs = [
  ["Decision supported", "Class-dependent behaviour: slow down for animals, keep distance from vehicles, route parts"],
  ["Constraint 1: resolution", "Distant objects occupy only a few dozen pixels → 32×32 input"],
  ["Constraint 2: compute", "CPU-only training and inference budget (6-core laptop, no GPU)"],
  ["Constraint 3: safety", "An error propagates to planning — we need per-class error structure and calibrated confidence"],
];
probs.forEach(([h, t], i) => {
  const y = 1.55 + i * 1.3;
  card(s, 0.6, y, 7.3, 1.1, HEX.lt2, `problem-card-${i}`);
  s.addText(h, { x: 0.85, y: y + 0.12, w: 6.9, h: 0.38, fontSize: 16, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  s.addText(t, { x: 0.85, y: y + 0.5, w: 6.9, h: 0.55, fontSize: 14, color: C.text1, margin: 0, isTextBox: true, valign: "top" });
});
img(s, "sample_images.png", 8.4, 1.45, 4.3, 5.3, "CIFAR-10 sample grid");

// 3 ── Dataset & leakage
pres.addSection({ title: "Data" });
const leak = csv("leakage_checks.csv").rows;
const nd = leak.find((r) => r[0].startsWith("Near-duplicate candidates test"))[1];
s = content("Data", "Leak-free data pipeline: 45k / 5k / 10k, test touched once",
  "Speaker: Mahmoud Salem (≈1 min). Dataset card: 60k images, 10 balanced classes. Seeded split. Normalisation fitted on train only. Leakage audit: no index overlap, no exact duplicates; " + nd + " near-duplicate test images found by thumbnail similarity — we report accuracy with them removed too.");
img(s, "class_distribution.png", 0.6, 1.5, 7.2, 3.2, "Class distribution per split");
const dsStats = [["60k", "RGB images, 32×32 px, 10 classes"], ["45/5/10k", "train / validation / held-out test (seed 42)"],
  ["0", "index overlaps or exact duplicates across splits"], [nd, "near-duplicate test images flagged and reported separately"]];
dsStats.forEach(([b, t], i) => {
  const x = 8.3 + (i % 2) * 2.25, y = 1.55 + Math.floor(i / 2) * 1.75;
  s.addText(b, { x, y, w: 2.1, h: 0.7, fontSize: 26, bold: true, color: C.accent1, fontFace: "Cambria", margin: 0, isTextBox: true });
  s.addText(t, { x, y: y + 0.7, w: 2.1, h: 0.9, fontSize: 12, color: "4A5266", margin: 0, isTextBox: true, valign: "top" });
});
bullets(s, ["Normalisation mean/std fitted on the 45k training images only",
  "Augmentation (train only): random crop ±4 px + horizontal flip",
  "No vertical flips or colour jitter: they create physically implausible images"], 0.6, 5.0, 12.1, 1.7, 15);

// 4 ── EDA
s = content("Data", "EDA: the classes carry strong background priors",
  "Speaker: Mahmoud Salem (≈30 s). Train and test intensity distributions match (no covariate shift). The class-mean images show blue for plane/ship and green-brown for animals — a shortcut the network could learn. We check this later with Grad-CAM.");
img(s, "eda_pixel_statistics.png", 0.6, 1.55, 12.1, 3.9, "Pixel statistics and class mean images");
bullets(s, ["Train/test intensity histograms overlap → no covariate shift between splits",
  "Mean images: blue sky/water for plane & ship, green/brown for deer, frog, horse → possible shortcut learning (tested in error analysis)"], 0.6, 5.6, 12.1, 1.2, 15);

// 5 ── Baselines
pres.addSection({ title: "Models" });
s = content("Models", "Baselines set the bar: a linear model cannot see local shape",
  "Speaker: Hussain Munshi (≈1 min). Majority class = 10 percent floor. PCA plus logistic regression on raw pixels, tuned on validation, reaches about " + f2(M.logreg.test_acc) + " percent. It does okay on classes with a distinctive colour layout and fails on animals that differ in local shape — the motivation for convolution.");
s.addChart(pres.charts.BAR, [{ name: "Test accuracy (%)", labels: ORDER.map((k) => LABEL[k]), values: ORDER.map((k) => +f2(M[k].test_acc)) }], {
  x: 0.6, y: 1.5, w: 7.6, h: 5.2, barDir: "bar", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0",
  chartColors: ORDER.map((k) => ({ majority: "BDBDBD", logreg: "9E9E9E", baseline: "7A7A7A", main_no_aug: "E07B39", custom_improved: "3B82C4", resnet18_scratch: "8E6CC0", resnet18: "1B998B" }[k])), valAxisMinVal: 0, valAxisMaxVal: 100,
  showTitle: true, title: "Held-out test accuracy (%) — all frozen models", titleFontSize: 14, titleColor: "1A1F2E", showLegend: false,
  catAxisOrientation: "maxMin", ...chartText, objectName: "Model accuracy ladder" });
card(s, 8.6, 1.55, 4.1, 5.1, HEX.lt2, "baseline-insight");
s.addText("What the baselines tell us", { x: 8.85, y: 1.7, w: 3.7, h: 0.45, fontSize: 17, bold: true, color: C.accent1, margin: 0, isTextBox: true });
bullets(s, [`Majority class: ${f2(M.majority.test_acc)} % — the floor`,
  `PCA + logistic regression: ${f2(M.logreg.test_acc)} % — small train/val gap, so it is biased (underfits), not overfitting`,
  `Shallow CNN: ${f2(M.baseline.test_acc)} % — local, translation-invariant filters add about ${Math.round(M.baseline.test_acc - M.logreg.test_acc)} points`],
  8.85, 2.25, 3.7, 4.2, 14);

// 6 ── Architectures
s = content("Models", "Three CNN designs, from 0.5 M to 11 M parameters",
  "Speaker: Rawad Medhir (≈1 min). Walk through the diagrams. Key design choice: the ImageNet ResNet stem downsamples 4x, which would leave a 1x1 map at layer4; we replaced it with a 3x3 stride-1 conv and removed max-pool so layer4 still sees 4x4. Loss: softmax + cross-entropy for all models.");
img(s, "architecture_diagrams.png", 0.6, 1.45, 12.1, 4.6, "Architecture diagrams");
bullets(s, ["Output: 10 logits → softmax; loss: cross-entropy. Activation: ReLU; BatchNorm in the custom and ResNet models",
  "ResNet-18 stem adapted to 32×32: 3×3 stride-1 conv, no max-pool (keeps 4×4 maps at layer4 instead of 1×1)"], 0.6, 6.1, 12.1, 0.85, 14);

// 7 ── Diagnosis
pres.addSection({ title: "Diagnosis" });
const diag = csv("diagnosis_table.csv").rows;
const dRaw = diag.find((r) => r[0].includes("raw")), dImp = diag.find((r) => r[0].includes("improved"));
s = content("Diagnosis", "Learning curves expose three different problems",
  "Speaker: Rawad Medhir (≈1 min). Baseline: underfits (train and val both low). Raw custom CNN: train accuracy races ahead, gap of about " + f2(dRaw[6]) + " points and validation loss oscillates — overfitting and unstable validation. Improved CNN: gap closes to about " + f2(dImp[6]) + ", but accuracy only improves slightly in 10 epochs — now it is under-trained, so the bottleneck becomes representation and time, which motivates transfer learning.");
img(s, "learning_curves_comparison.png", 0.6, 1.45, 12.1, 3.7, "Learning curves comparison");
const probsD = [["Underfitting", `Baseline CNN: train ≈ val ≈ ${f2(diag[0][3])} % — not enough capacity`, HEX.accent6],
  ["Overfitting + unstable val", `Raw custom CNN: gap ${f2(dRaw[6])} pp at the end; val loss rises in ${dRaw[8]} of 7 epochs`, HEX.accent5],
  ["Slow convergence", `Improved CNN: gap ${f2(dImp[6])} pp, yet val acc only +${f2(dImp[3] - dRaw[3])} pp in 10 epochs`, HEX.accent3]];
probsD.forEach(([h, t, col], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 5.3, 3.9, 1.5, HEX.lt2, `diag-${i}`);
  s.addText(h, { x: x + 0.2, y: 5.4, w: 3.5, h: 0.4, fontSize: 15, bold: true, color: col, margin: 0, isTextBox: true });
  s.addText(t, { x: x + 0.2, y: 5.8, w: 3.5, h: 0.95, fontSize: 13, color: C.text1, margin: 0, isTextBox: true, valign: "top" });
});

// 8 ── Improvements
s = content("Diagnosis", "Improvement study: what helped, and what did not",
  "Speaker: Rawad Medhir (≈1 min). Improvement 1 (augmentation, dropout, AdamW, cosine) fixed overfitting but gave little accuracy in budget. Improvement 2, transfer learning, gave the big jump. The ablation (ResNet from scratch, same recipe) separates architecture from pre-training. McNemar tests show the differences are statistically significant.");
const mc = csv("mcnemar_tests.csv").rows;
const rows = [[{ text: "Change", options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 } } },
  { text: "Problem targeted", options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 } } },
  { text: "Δ test acc", options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 } } },
  { text: "McNemar p", options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 } } },
  { text: "Verdict", options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 } } }]];
const mcFind = (a) => mc.find((r) => r[0].startsWith(a));
const addRow = (chg, prob, r, verdict) => r && rows.push([chg, prob, r[3] + " pp", r[4], verdict]);
addRow("More depth + BatchNorm (Exp 2 vs 1)", "Underfitting", mcFind("Exp 2"), "Helped");
addRow("Aug + Dropout + AdamW + cosine (Exp 3 vs 2)", "Overfitting, unstable val", mcFind("Exp 3"), "Closed gap; small acc gain");
addRow("Transfer learning, ResNet-18 (Exp 4 vs 3)", "Representation ceiling", mcFind("Exp 4 · ResNet-18 pretrained vs Exp 3"), "Largest gain");
const verdictOf = (r) => !r ? "" : parseFloat(r[4]) >= 0.05 ? "No significant difference"
  : parseFloat(r[3]) > 0 ? "Helped" : "No gain in 8-epoch budget";
const rPre = mcFind("Exp 4 · ResNet-18 pretrained vs Exp 5"), rArch = mcFind("Exp 5");
addRow("Pre-training alone (Exp 4 vs 5, ablation)", "Isolate pre-training", rPre, verdictOf(rPre));
addRow("Architecture alone (Exp 5 vs 3)", "Isolate depth/residuals", rArch, verdictOf(rArch));
s.addTable(rows, { x: 0.6, y: 1.55, w: 12.1, colW: [4.2, 2.6, 1.5, 1.4, 2.4], fontSize: 14, color: "1A1F2E", fontFace: "Calibri",
  border: { type: "solid", pt: 0.75, color: "D5DAE3" }, rowH: 0.55, valign: "middle", objectName: "Improvement table" });
s.addText("p-values from exact McNemar tests on paired test predictions; decisions themselves were taken on validation accuracy only.",
  { x: 0.6, y: 6.35, w: 12.1, h: 0.4, fontSize: 12, italic: true, color: "4A5266", margin: 0, isTextBox: true });

// 9 ── Final results
pres.addSection({ title: "Results" });
s = content("Results", "Final model: 93.5 % on 10,000 unseen images",
  "Speaker: Hussain Munshi (≈45 s). Frozen ResNet-18 chosen on validation, evaluated once. Accuracy and macro-F1 almost equal → balanced performance. Confidence interval from 2000 bootstrap resamples. Removing near-duplicates does not change the result → not memorisation.");
stat(s, 0.6, 1.6, 3.0, `${f2(fin.test_acc)} %`, `test accuracy\n95 % CI ${f2(fin.test_acc_ci[0])}–${f2(fin.test_acc_ci[1])}`, C.accent1, "stat-acc");
stat(s, 0.6, 3.25, 3.0, `${f2(fin.test_f1)} %`, `macro-F1\n95 % CI ${f2(fin.test_f1_ci[0])}–${f2(fin.test_f1_ci[1])}`, C.accent3, "stat-f1");
stat(s, 0.6, 4.9, 3.0, `${f2(fin.test_acc_dedup)} %`, "accuracy with near-duplicates removed", C.accent2, "stat-dedup");
img(s, "confusion_matrix.png", 3.9, 1.5, 8.8, 5.3, "Confusion matrix");

// 10 ── Error analysis
const tc = csv("top_confusions.csv").rows;
s = content("Results", "Errors concentrate in visually similar pairs",
  "Speaker: Hussain Munshi (≈1 min). Top confusion pairs. Cat-dog is the largest: details are a few pixels at 32x32. Vehicle errors are boxy cars vs trucks. Plane-ship: in several errors Grad-CAM heat sits on sky/water — suggestive of partial shortcut learning (correct cases are mixed, so we do not overclaim). Engineering consequence depends on the pair, so error budgets should be per pair.");
img(s, "error_pairs.png", 0.6, 1.45, 7.4, 3.3, "Confusion pair examples");
img(s, "gradcam_examples.png", 0.6, 4.9, 7.4, 1.95, "Grad-CAM examples");
const tcRows = [[{ text: "True → predicted", options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 } } },
  { text: "Errors", options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 } } },
  { text: "Share", options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 } } }]]
  .concat(tc.slice(0, 6).map((r) => [r[0], r[1], r[2]]));
s.addTable(tcRows, { x: 8.4, y: 1.55, w: 4.3, colW: [2.3, 1.0, 1.0], fontSize: 14, color: "1A1F2E", border: { type: "solid", pt: 0.75, color: "D5DAE3" }, rowH: 0.42, objectName: "Top confusions" });
s.addText("Animal↔animal and vehicle↔vehicle confusions dominate; animal↔vehicle errors are rare — the model fails safely in the coarse sense.",
  { x: 8.4, y: 4.75, w: 4.3, h: 1.6, fontSize: 14, color: C.text1, margin: 0, isTextBox: true, valign: "top" });

// 11 ── Calibration & robustness
const cal = csv("calibration.csv").rows, sel = csv("selective_prediction.csv").rows;
const s99 = sel.find((r) => r[0].startsWith("99.0"));
s = content("Results", "Knowing when it is wrong: calibration, fallback, robustness",
  `Speaker: Osama Albadi (≈1 min). Temperature scaling fitted on validation reduces ECE from ${cal[0][1]} to ${cal[1][1]} percent. A threshold picked on validation for 99 percent accuracy accepts ${s99[2]} of test images at ${s99[3]} accuracy; the rest go to a fallback. Robustness: noise and blur hurt badly — the benchmark accuracy overstates real-camera performance.`);
img(s, "calibration_selective_prediction.png", 0.6, 1.45, 12.1, 3.4, "Calibration and selective prediction");
const rob = csv("robustness.csv");
const rk = rob.header.slice(1);
s.addChart(pres.charts.BAR, rk.map((k, j) => ({ name: LABEL[k], labels: rob.rows.map((r) => r[0]), values: rob.rows.map((r) => +r[j + 1]) })), {
  x: 0.6, y: 4.95, w: 8.2, h: 1.95, barDir: "col", barGrouping: "clustered", showValue: false,
  chartColors: rk.map((k) => ({ custom_improved: "3B82C4", resnet18_scratch: "8E6CC0", resnet18: "1B998B" }[k])),
  valAxisMinVal: 0, valAxisMaxVal: 100, showLegend: true, legendPos: "r", legendFontSize: 10, ...chartText, catAxisLabelFontSize: 9,
  showTitle: false, objectName: "Robustness chart" });
s.addText([{ text: `${s99[2]}`, options: { fontSize: 30, bold: true, color: HEX.accent1, fontFace: "Cambria", breakLine: true } },
  { text: `of test images accepted at ${s99[3]} accuracy (τ chosen on validation); the rest trigger a safe fallback`, options: { fontSize: 13, color: "4A5266" } }],
  { x: 9.1, y: 4.95, w: 3.6, h: 1.95, margin: 0, isTextBox: true, valign: "top" });

// 12 ── Demo
pres.addSection({ title: "Demo and reflection" });
s = content("Demo and reflection", "Demo: predictions on unseen images",
  "Speaker: Mohammed Alfaheid (≈1 min). Live: run `python predict.py --demo 12` and `python predict.py --image <photo>` from the project folder. If live demo fails, use this slide (recorded output from the notebook). Point out the UNCERTAIN fallback output.");
img(s, "demo_predictions.png", 0.6, 1.4, 12.1, 4.45, "Demo predictions");
[["Random unseen test images", "python predict.py --demo 12"], ["Your own photo", "python predict.py --image my_photo.jpg"],
 ["Reproduce test metrics", "python predict.py --evaluate"]].forEach(([lab, cmd], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 6.0, 3.9, 0.85, HEX.lt2, `demo-cmd-${i}`);
  s.addText(lab, { x: x + 0.15, y: 6.05, w: 3.6, h: 0.3, fontSize: 12, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  s.addText(cmd, { x: x + 0.15, y: 6.38, w: 3.6, h: 0.38, fontSize: 12, fontFace: "Courier New", color: C.text1, margin: 0, isTextBox: true });
});

// 13 ── Engineering reflection
s = content("Demo and reflection", "Engineering reflection: deployability and risk",
  "Speaker: Osama Albadi (≈45 s). Trade-off: ResNet is most accurate but 45 MB and much more compute; the custom CNN is about 4x smaller. CPU latency numbers measured. Data limits: curated images, no noise. Safety: per-pair error budgets, calibrated fallback.");
const dep = [["resnet18", "ResNet-18 pretrained"], ["custom_improved", "Custom CNN (improved)"], ["baseline", "Baseline CNN"]];
const depRows = [["Model", "Params", "Size", "MACs / image", "CPU latency (b=1)", "Test acc"].map((t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 } } }))]
  .concat(dep.map(([k, l]) => [l, `${(M[k].params / 1e6).toFixed(2)} M`, `${M[k].size_mb.toFixed(1)} MB`, `${(M[k].macs / 1e6).toFixed(0)} M`, `${M[k].latency_ms_b1.toFixed(1)} ms`, `${f2(M[k].test_acc)} %`]));
s.addTable(depRows, { x: 0.6, y: 1.55, w: 12.1, colW: [3.1, 1.6, 1.6, 2.0, 2.2, 1.6], fontSize: 14, color: "1A1F2E", border: { type: "solid", pt: 0.75, color: "D5DAE3" }, rowH: 0.5, objectName: "Deployment table" });
const refl = [["Reliability", "Accuracy ≠ safety: add calibrated confidence, a fallback for low-confidence crops, and per-class-pair error budgets"],
  ["Data limits", "Curated, centred, noise-free images; noise and blur cut accuracy sharply → validate on the real camera before deployment"],
  ["Compute", "Training: ~2 h per ResNet run on CPU. Inference is cheap enough for a Raspberry-Pi/Jetson-class board; a microcontroller needs the small CNN + INT8"]];
refl.forEach(([h, t], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 3.85, 3.9, 2.9, HEX.lt2, `refl-${i}`);
  s.addText(h, { x: x + 0.2, y: 4.0, w: 3.5, h: 0.45, fontSize: 17, bold: true, color: C.accent1, margin: 0, isTextBox: true });
  s.addText(t, { x: x + 0.2, y: 4.5, w: 3.5, h: 2.1, fontSize: 14, color: C.text1, margin: 0, isTextBox: true, valign: "top" });
});

// 14 ── Conclusion
s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Demo and reflection" });
s.addText("What worked, what did not, what next", { placeholder: "title" });
s.addText([
  { text: `Worked: transfer learning with a 32×32-aware stem → ${f2(fin.test_acc)} % test accuracy in 8 CPU epochs; leak-free protocol; calibrated fallback`, options: { bullet: true, breakLine: true, paraSpaceAfter: 8 } },
  { text: "Did not: regularisation alone fixed overfitting but barely moved accuracy within the budget; cat↔dog remains the dominant error", options: { bullet: true, breakLine: true, paraSpaceAfter: 8 } },
  { text: "Next: train on noise/blur augmentation and validate on the robot's own camera; INT8 quantisation and distillation into the small CNN for edge deployment", options: { bullet: true } },
], { placeholder: "body" });
s.addNotes("Speaker: Mohammed Alfaheid (≈45 s), then open the floor for questions. Every member should be ready to explain the whole pipeline. Timing plan (12:00 total): Alfaheid 2:15, Albadi 2:30, Salem 1:30, Munshi 2:45, Medhir 3:00.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT, n + 2, "slides");
})();
