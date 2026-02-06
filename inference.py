from __future__ import annotations

import os
import random
import argparse
from typing import Optional

import torch
import torch.nn.functional as F
from torchvision import datasets, transforms

from network import TwoLayerNet, DATA_DIR, SAVE_PATH


SEED = 123


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_mnist_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )


def load_model(device: torch.device, checkpoint: str = SAVE_PATH) -> TwoLayerNet:
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(
            f"checkpoint not found: {checkpoint}\n"
            f"请先运行 network.py 训练并生成该文件。"
        )
    model = TwoLayerNet().to(device)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def predict_tensor(model: torch.nn.Module, x: torch.Tensor) -> tuple[int, float, torch.Tensor]:
    """
    x: (1,1,28,28) 已按训练时做 Normalize
    returns: (pred_label, confidence, prob_vector[10])
    """
    logits = model(x)
    prob = F.softmax(logits, dim=1).squeeze(0)  # (10,)
    pred = int(prob.argmax().item())
    conf = float(prob[pred].item())
    return pred, conf, prob


@torch.no_grad()
def predict_image_path(model: torch.nn.Module, device: torch.device, path: str, invert: bool = False) -> None:
    from PIL import Image, ImageOps

    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"image not found: {path}")

    tfm = get_mnist_transform()

    img = Image.open(path).convert("L")
    img = img.resize((28, 28), resample=Image.BILINEAR)
    if invert:
        img = ImageOps.invert(img)

    x = tfm(img).unsqueeze(0).to(device)  # (1,1,28,28)

    pred, conf, prob = predict_tensor(model, x)
    top3 = torch.topk(prob, k=3)
    top3_str = ", ".join([f"{int(i)}:{float(v):.3f}" for v, i in zip(top3.values, top3.indices)])
    print(f"Local image: {path}")
    print(f"pred={pred} conf={conf:.3f} top3=[{top3_str}]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference on a single image with TwoLayerNet")
    parser.add_argument("-i", "--image", required=True, help="Path to input image (28x28 or will be resized).")
    parser.add_argument("-c", "--checkpoint", default=SAVE_PATH, help="Path to model checkpoint.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Device to run on.")
    parser.add_argument("--invert", action="store_true", help="Invert image colors (useful if white background).")
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if (args.device is None and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    print(f"device: {device}")

    model = load_model(device, checkpoint=args.checkpoint)
    predict_image_path(model, device, args.image, invert=args.invert)


if __name__ == "__main__":
    main()