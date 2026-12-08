"""
Ablation experiment (D5): adapted ResNet-18 trained FROM SCRATCH (random init).

Identical to Experiment 4 in every respect (seed, split, normalization, augmentation,
optimizer, LR, schedule, epochs, batch size) except `pretrained=False`.
This isolates the contribution of ImageNet pre-training from that of the architecture.

Usage (from the project root):
    python experiments/ablation_resnet18_scratch.py
Outputs:
    checkpoints/best_resnet18_scratch.pth
    results/logs/history_resnet18_scratch.json
"""
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Same training-only statistics as the main notebook (computed on the 45k train subset, seed 42)
MEAN = [0.4917, 0.4823, 0.4467]
STD = [0.2471, 0.2435, 0.2616]

aug_tf = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
base_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

train_aug = torchvision.datasets.CIFAR10("./data", train=True, download=True, transform=aug_tf)
train_base = torchvision.datasets.CIFAR10("./data", train=True, download=False, transform=base_tf)
train_set, _ = random_split(train_aug, [45000, 5000], generator=torch.Generator().manual_seed(SEED))
_, val_set = random_split(train_base, [45000, 5000], generator=torch.Generator().manual_seed(SEED))

train_loader = DataLoader(train_set, batch_size=128, shuffle=True, num_workers=0)
val_loader = DataLoader(val_set, batch_size=128, shuffle=False, num_workers=0)


def get_resnet18_cifar(num_classes=10, pretrained=True):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


model = get_resnet18_cifar(pretrained=False).to(device)
criterion = nn.CrossEntropyLoss()
EPOCHS = 8
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "epoch_time_s": []}
best_val = 0.0
t0 = time.time()
for epoch in range(EPOCHS):
    te = time.time()
    model.train()
    rl, corr, tot = 0.0, 0, 0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        rl += loss.item() * x.size(0)
        corr += out.argmax(1).eq(y).sum().item()
        tot += y.size(0)
    model.eval()
    vl, vc, vt = 0.0, 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            vl += criterion(out, y).item() * x.size(0)
            vc += out.argmax(1).eq(y).sum().item()
            vt += y.size(0)
    scheduler.step()
    tr_loss, tr_acc, va_loss, va_acc = rl / tot, 100 * corr / tot, vl / vt, 100 * vc / vt
    for k, v in zip(["train_loss", "train_acc", "val_loss", "val_acc", "epoch_time_s"],
                    [tr_loss, tr_acc, va_loss, va_acc, time.time() - te]):
        history[k].append(v)
    if va_acc > best_val:
        best_val = va_acc
        torch.save(model.state_dict(), "checkpoints/best_resnet18_scratch.pth")
    print(f"Epoch [{epoch+1}/{EPOCHS}] | Train Loss: {tr_loss:.4f}, Acc: {tr_acc:.2f}% | "
          f"Val Loss: {va_loss:.4f}, Acc: {va_acc:.2f}%", flush=True)
    with open("results/logs/history_resnet18_scratch.json", "w") as f:
        json.dump({**history, "best_val_acc": best_val, "total_time_s": time.time() - t0,
                   "completed_epochs": epoch + 1}, f, indent=2)

print(f"--> Finished in {time.time()-t0:.1f}s | Best Val Acc: {best_val:.2f}%", flush=True)
sys.exit(0)
