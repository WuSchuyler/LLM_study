from __future__ import annotations

import os
import random

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

# =========================
# 固定超参数（写死在程序里）
# =========================
SEED = 42
DATA_DIR = "./data"         
BATCH_SIZE = 256
EPOCHS = 20
LR = 1e-3
WEIGHT_DECAY = 2e-4
HIDDEN = 1024
DROPOUT = 0.1
NUM_WORKERS = 2
LABEL_SMOOTHING = 0.05
SAVE_PATH = r"checkpoints\\twolayer_mnist.pt"



def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TwoLayerNet(nn.Module):
    """两层（两次线性变换）: 784 -> H -> 10"""

    def __init__(self, hidden: int = HIDDEN, dropout: float = DROPOUT) -> None:
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, 10)

        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_normal_(self.fc2.weight, nonlinearity="linear")
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)  # (N, 784)
        x = self.act(self.fc1(x))
        x = self.drop(x)
        x = self.fc2(x)            # logits (N, 10)
        return x


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0

    it = tqdm(loader, desc="eval", leave=False)
    for x, y in it:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = model(x).argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()

        if hasattr(it, "set_postfix"):
            it.set_postfix(acc=f"{(correct / max(total, 1)) * 100:.2f}%")

    return correct / max(total, 1)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler | None,
    epoch: int,
) -> float:
    model.train()
    total_loss, total = 0.0, 0
    use_amp = scaler is not None

    it = tqdm(loader, desc=f"train {epoch:02d}", leave=False)
    for x, y in it:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.cuda.amp.autocast():
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        bs = y.size(0)
        total_loss += loss.item() * bs
        total += bs

        if hasattr(it, "set_postfix"):
            it.set_postfix(loss=f"{(total_loss / max(total, 1)):.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")

    return total_loss / max(total, 1)


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    tfm = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )

    # 直接联网下载（download=True）
    print("Preparing MNIST (download if needed)...")
    train_ds = datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=tfm)
    test_ds = datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=tfm)
    print(f"train samples: {len(train_ds)} | test samples: {len(test_ds)}")

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=1024,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin,
    )

    model = TwoLayerNet().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    best_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        loss = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler, epoch)
        acc = evaluate(model, test_loader, device)
        scheduler.step()

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), SAVE_PATH)

        print(f"epoch={epoch:02d} loss={loss:.4f} test_acc={acc*100:.2f}% best={best_acc*100:.2f}%")

    print(f"best model saved to: {SAVE_PATH}")


if __name__ == "__main__":
    main()