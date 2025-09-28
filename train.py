# train.py
# 训练 TinyCNN（MNIST），含数据增强与验证，保存 best.pt / last.pt
# 依赖：torch, torchvision, tqdm
# 使用：python train.py --epochs 8 --batch-size 128

from __future__ import annotations
import os
import random
import argparse
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from Net import TinyCNN  # 确保 Net.py 与本文件同目录

def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 为了可复现，关闭 cudnn 的非确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_dataloaders(data_root: str, batch_size: int, num_workers: int = 0) -> Tuple[DataLoader, DataLoader]:
    """
    MNIST 数据：训练集 + 测试集
    训练集增强：随机裁切(含padding)、旋转/平移/缩放、随机擦除；同时做标准化
    """
    # MNIST 均值/方差（灰度）
    mean, std = (0.1307,), (0.3081,)

    train_tf = transforms.Compose([
        transforms.RandomCrop(28, padding=2),
        transforms.RandomAffine(
            degrees=10,          # 轻度旋转
            translate=(0.05, 0.05),
            scale=(0.95, 1.05),
            shear=5
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1), ratio=(0.3, 3.3), value=0),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = datasets.MNIST(root=data_root, train=True, download=True, transform=train_tf)
    test_set  = datasets.MNIST(root=data_root, train=False, download=True, transform=test_tf)

    # Windows 上建议 num_workers=0；Linux 可设为 2/4
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=False, drop_last=False)
    test_loader  = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=False, drop_last=False)
    return train_loader, test_loader

def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()

def train_one_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()
    running_loss, running_acc = 0.0, 0.0
    pbar = tqdm(loader, desc="Train", leave=False)
    for imgs, labels in pbar:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.autocast(device_type=device.type, dtype=torch.float16 if device.type == "cuda" else torch.bfloat16):
                logits = model(imgs)
                loss = criterion(logits, labels)
            scaler.scale(loss).reweight = None
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
        acc = accuracy(logits.detach(), labels)
        running_loss += loss.item() * imgs.size(0)
        running_acc  += acc * imgs.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{acc*100:.2f}%")
    n = len(loader.dataset)
    return running_loss / n, running_acc / n

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, running_acc = 0.0, 0.0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss = criterion(logits, labels)
        acc = accuracy(logits, labels)
        running_loss += loss.item() * imgs.size(0)
        running_acc  += acc * imgs.size(0)
    n = len(loader.dataset)
    return running_loss / n, running_acc / n

def save_ckpt(model, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(path))

def parse_args():
    p = argparse.ArgumentParser(description="Train TinyCNN on MNIST")
    p.add_argument("--data-root", type=str, default="./data", help="MNIST 数据根目录")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--num-workers", type=int, default=0, help="Windows 建议 0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", action="store_true", help="启用混合精度（CUDA 下有效）")
    p.add_argument("--weights-dir", type=str, default="weights")
    return p.parse_args()

def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device)
    print(f"Device: {device}")

    train_loader, test_loader = get_dataloaders(args.data_root, args.batch_size, args.num_workers)

    model = TinyCNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and device.type == "cuda"))

    best_acc = 0.0
    weights_dir = Path(args.weights_dir)
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler if scaler.is_enabled() else None)
        te_loss, te_acc = evaluate(model, test_loader, criterion, device)
        print(f"  train: loss={tr_loss:.4f}, acc={tr_acc*100:.2f}%")
        print(f"  test : loss={te_loss:.4f}, acc={te_acc*100:.2f}%")

        # 保存 last
        save_ckpt(model, weights_dir / "last.pt")
        # 保存 best
        if te_acc > best_acc:
            best_acc = te_acc
            save_ckpt(model, weights_dir / "best.pt")
            print(f"  [*] best improved to {best_acc*100:.2f}%, saved: {weights_dir/'best.pt'}")

    print("\nDone. Weights saved to:", weights_dir.resolve())

if __name__ == "__main__":
    main()
