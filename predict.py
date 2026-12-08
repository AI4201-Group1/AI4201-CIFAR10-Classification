"""
AI4201 - CIFAR-10 inference with the frozen, adapted ResNet-18 (final model).

Examples (run from the project root):
    python predict.py --image path/to/photo.jpg          # classify your own image(s)
    python predict.py --image a.png b.png c.png
    python predict.py --demo 12                           # 12 random unseen CIFAR-10 test images
    python predict.py --evaluate                          # reproduce the held-out test metrics

Any input image is converted to RGB and resized to 32x32 (the model's native resolution).
The script reads results/logs/deployment_config.json (normalisation statistics fitted on the training
subset, the temperature fitted on validation data and the 99 %-accuracy confidence threshold);
predictions below that threshold are reported as UNCERTAIN so a safe fallback can be triggered.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.models as models
import torchvision.transforms as T

ROOT = os.path.dirname(os.path.abspath(__file__))
CFG_PATH = os.path.join(ROOT, "results", "logs", "deployment_config.json")
DEFAULT_CFG = {  # fallback if the notebook has not been run yet
    "model": "best_resnet18.pth",
    "mean": [0.4917, 0.4823, 0.4467], "std": [0.2471, 0.2435, 0.2616],
    "temperature": 1.0, "threshold_99": 0.0,
    "classes": ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
}


def build_resnet18_cifar(num_classes=10):
    m = models.resnet18(weights=None)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def load(cfg, device):
    model = build_resnet18_cifar(len(cfg["classes"]))
    state = torch.load(os.path.join(ROOT, "checkpoints", cfg["model"]), map_location=device)
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def classify(model, x, cfg, device):
    """x: normalised tensor (N,3,32,32). Returns probabilities (N,10) after temperature scaling."""
    return F.softmax(model(x.to(device)).cpu() / cfg["temperature"], dim=1)


def describe(p, cfg, k=3):
    top = torch.argsort(p, descending=True)[:k].tolist()
    best = top[0]
    label = cfg["classes"][best] if p[best] >= cfg["threshold_99"] else "UNCERTAIN -> fallback"
    alts = ", ".join(f"{cfg['classes'][i]} {p[i]:.1%}" for i in top)
    return label, alts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", nargs="+", help="image file(s) to classify")
    ap.add_argument("--demo", type=int, metavar="N", help="classify N random unseen CIFAR-10 test images")
    ap.add_argument("--evaluate", action="store_true", help="evaluate on the full 10,000-image test set")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    if not (args.image or args.demo or args.evaluate):
        ap.error("give --image, --demo or --evaluate")

    cfg = DEFAULT_CFG
    if os.path.exists(CFG_PATH):
        with open(CFG_PATH) as f:
            cfg = json.load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load(cfg, device)
    tf = T.Compose([T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])
    print(f"Model: {cfg['model']} | T = {cfg['temperature']:.3f} | threshold = {cfg['threshold_99']:.3f} | device = {device}")

    if args.image:
        from PIL import Image
        for path in args.image:
            img = Image.open(path).convert("RGB").resize((32, 32), Image.BICUBIC)
            t0 = time.perf_counter()
            p = classify(model, tf(img).unsqueeze(0), cfg, device)[0]
            ms = 1000 * (time.perf_counter() - t0)
            label, alts = describe(p, cfg)
            print(f"{path}: {label:<22} | top-3: {alts} | {ms:.1f} ms")

    if args.demo or args.evaluate:
        test = torchvision.datasets.CIFAR10(os.path.join(ROOT, "data"), train=False, download=True, transform=tf)

    if args.demo:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(test), args.demo, replace=False)
        x = torch.stack([test[i][0] for i in idx])
        probs = classify(model, x, cfg, device)
        n_ok = 0
        for i, p in zip(idx, probs):
            label, alts = describe(p, cfg)
            truth = cfg["classes"][test.targets[i]]
            mark = "OK " if label == truth else ("-- " if label.startswith("UNCERTAIN") else "ERR")
            n_ok += label == truth
            print(f"[{mark}] test #{i:5d} true={truth:<6} -> {label:<22} | {alts}")
        print(f"{n_ok}/{args.demo} correct")

    if args.evaluate:
        from sklearn.metrics import accuracy_score, classification_report, f1_score
        loader = torch.utils.data.DataLoader(test, batch_size=256, shuffle=False)
        y_true, y_pred = [], []
        for x, y in loader:
            y_pred += classify(model, x, cfg, device).argmax(1).tolist()
            y_true += y.tolist()
        print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
        print(f"Macro-F1 : {f1_score(y_true, y_pred, average='macro'):.4f}")
        print(classification_report(y_true, y_pred, target_names=cfg["classes"], digits=4))


if __name__ == "__main__":
    main()
