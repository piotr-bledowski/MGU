"""Fine-tune a small MobileNetV3-Small segmentation head on Oxford-IIIT Pet cat trimaps
and export ONNX for Unity Barracuda (<~20 MB, ops Barracuda supports: no ArgMax in graph)."""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from models import CatSegmentationMobileNetSmall, SegmentationLogitsWrapper

# ── paths ────────────────────────────────────────────────────────────────
DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "segmentation"
IMAGES_DIR = DATA_ROOT / "images"
TRIMAPS_DIR = DATA_ROOT / "annotations" / "trimaps"
TRAINVAL_TXT = DATA_ROOT / "annotations" / "trainval.txt"
TEST_TXT = DATA_ROOT / "annotations" / "test.txt"
ONNX_OUT = Path(__file__).resolve().parent / "cat_segmentation.onnx"

# ── hyper-parameters ─────────────────────────────────────────────────────
NUM_CLASSES = 2  # background, cat-foreground
BATCH_SIZE = 8
LR = 1e-3
EPOCHS = 5
INPUT_SIZE = 128


def _parse_split(txt_path: Path) -> list[str]:
    """Return list of cat-only image stems from a split file.
    Cat images start with an uppercase letter."""
    names: list[str] = []
    for line in txt_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        stem = line.split()[0]
        if stem[0].isupper():
            names.append(stem)
    return names


class CatSegDataset(Dataset):
    def __init__(self, stems: list[str], img_size: int):
        self.stems = [
            s
            for s in stems
            if (IMAGES_DIR / f"{s}.jpg").exists()
            and (TRIMAPS_DIR / f"{s}.png").exists()
        ]
        self.img_size = img_size
        self.img_tf = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
                ),
            ]
        )

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, idx: int):
        stem = self.stems[idx]
        img = Image.open(IMAGES_DIR / f"{stem}.jpg").convert("RGB")
        mask = Image.open(TRIMAPS_DIR / f"{stem}.png")

        img = self.img_tf(img)

        mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)
        mask = np.array(mask, dtype=np.int64)
        # trimap: 1=foreground 2=background 3=boundary -> binary
        mask = np.where(mask == 1, 1, 0)
        mask = torch.from_numpy(mask).long()
        return img, mask


def compute_iou(pred: torch.Tensor, target: torch.Tensor, num_classes: int = 2):
    ious = []
    for c in range(num_classes):
        p = pred == c
        t = target == c
        inter = (p & t).sum().float()
        union = (p | t).sum().float()
        if union == 0:
            ious.append(float("nan"))
        else:
            ious.append((inter / union).item())
    return ious


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("using device:", device)

    train_stems = _parse_split(TRAINVAL_TXT)
    val_stems = _parse_split(TEST_TXT)

    train_ds = CatSegDataset(train_stems, INPUT_SIZE)
    val_ds = CatSegDataset(val_stems, INPUT_SIZE)
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    print(f"Train samples: {len(train_ds)}  Val samples: {len(val_ds)}")

    model = CatSegmentationMobileNetSmall(NUM_CLASSES).to(device)
    for p in model.encoder.parameters():
        p.requires_grad = False
    for p in model.head.parameters():
        p.requires_grad = True

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=LR
    )

    best_val_iou = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for images, masks in tqdm(
            train_loader, desc=f"Epoch {epoch}/{EPOCHS} [train]"
        ):
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            out = model(images)
            loss = criterion(out, masks)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
        train_loss = running_loss / len(train_ds)

        model.eval()
        all_ious: list[list[float]] = []
        correct, total = 0, 0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                out = model(images)
                pred = out.argmax(1)
                correct += (pred == masks).sum().item()
                total += masks.numel()
                for i in range(pred.size(0)):
                    all_ious.append(compute_iou(pred[i], masks[i]))

        pixel_acc = correct / total
        mean_iou = float(np.nanmean([i[1] for i in all_ious]))
        print(
            f"  loss={train_loss:.4f}  pixel_acc={pixel_acc:.4f}  fg_IoU={mean_iou:.4f}"
        )

        if mean_iou > best_val_iou:
            best_val_iou = mean_iou
            torch.save(model.state_dict(), "best_cat_seg.pth")

    print(f"\nBest foreground IoU: {best_val_iou:.4f}")
    print("Exporting to ONNX …")

    model.load_state_dict(torch.load("best_cat_seg.pth", map_location=device))
    model.eval()

    wrapped = SegmentationLogitsWrapper(model).to(device).eval()

    dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE, device=device)
    torch.onnx.export(
        wrapped,
        dummy,
        str(ONNX_OUT),
        opset_version=11,
        input_names=["input"],
        output_names=["output"],
        dynamo=False,
        do_constant_folding=True,
    )
    size_mb = ONNX_OUT.stat().st_size / (1024 * 1024)
    print(f"Saved {ONNX_OUT} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
