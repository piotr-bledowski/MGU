"""Download a pretrained MobileNetV2 (ImageNet-1K) and export to ONNX.
No training is performed -- the model is used as-is."""

from pathlib import Path

import torch
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from models import NormalizedModel

ONNX_OUT = Path(__file__).resolve().parent / "imagenet_classifier.onnx"
INPUT_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading MobileNetV2 pretrained on ImageNet-1K …")
model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
model.eval()

wrapped = NormalizedModel(model).to(DEVICE).eval()

dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE, device=DEVICE)

print("Exporting to ONNX …")
torch.onnx.export(
    wrapped,
    dummy,
    str(ONNX_OUT),
    opset_version=9,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
)
print(f"Saved {ONNX_OUT}")

# Also write out the class labels for Unity to load at runtime
CLASSES_OUT = Path(__file__).resolve().parent / "imagenet_classes.txt"
labels = MobileNet_V2_Weights.IMAGENET1K_V1.meta["categories"]
CLASSES_OUT.write_text("\n".join(labels) + "\n", encoding="utf-8")
print(f"Saved {CLASSES_OUT} ({len(labels)} classes)")
