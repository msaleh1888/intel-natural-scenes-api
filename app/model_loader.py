"""
Model loading and access utilities.

Here we:
- Load the trained ResNet18 model from a checkpoint.
- Rebuild the architecture in code.
- Attach the saved weights.
- Keep class names for decoding predictions.
"""

from typing import List, Tuple, Optional

import torch
import torch.nn as nn
from torchvision import models

_model: Optional[torch.nn.Module] = None
_class_names: List[str] = []
_device: Optional[torch.device] = None


def load_model(model_path: str = "models/intel_resnet18.pt"):
    """
    Load the trained model from disk.

    Expected checkpoint format:
    {
        "state_dict": model.state_dict(),
        "classes": class_names (list of strings)
    }
    """
    global _model, _class_names, _device

    print(f"Loading model from: {model_path}")

    # 1) Choose device (CPU is fine for now)
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device for inference: {_device}")

    # 2) Load checkpoint
    checkpoint = torch.load(model_path, map_location=_device)

    _class_names = checkpoint["classes"]
    num_classes = len(_class_names)
    print(f"Loaded {num_classes} classes: {_class_names}")

    # 3) Rebuild ResNet18 architecture
    base_model = models.resnet18(weights=None)
    in_features = base_model.fc.in_features
    base_model.fc = nn.Linear(in_features, num_classes)

    # 4) Load the trained weights
    base_model.load_state_dict(checkpoint["state_dict"])

    # 5) Move to device and set to eval mode
    base_model.to(_device)
    base_model.eval()

    _model = base_model
    print("Model loaded and ready for inference.")

def get_model() -> Tuple[torch.nn.Module, List[str], torch.device]:
    """
    Return the loaded model, class names, and device.

    Raises an error if load_model() wasn't called yet.
    """
    if _model is None:
        raise RuntimeError("Model is not loaded. Call load_model() first.")
    return _model, _class_names, _device