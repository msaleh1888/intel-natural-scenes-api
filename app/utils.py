from typing import Tuple
from fastapi import UploadFile
from PIL import Image
from io import BytesIO

import torch
from torchvision import transforms

def uploadfile_to_pil_image(file: UploadFile) -> Image.Image:
    """
    Convert an uploaded file (UploadFile) into a PIL.Image object.

    Steps:
    - Read the file contents into memory (bytes).
    - Wrap bytes in a BytesIO stream.
    - Open it with PIL.Image.
    """
    image_bytes = file.file.read()  # read bytes from the underlying file
    image_stream = BytesIO(image_bytes)
    image = Image.open(image_stream).convert("RGB")  # ensure RGB

    return image
# Define the same transforms as training (resize + normalize)
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]

transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ]
)

def preprocess_image_to_tensor(image: Image.Image, device: torch.device) -> torch.Tensor:
    """
    Apply the same preprocessing as in training and move to the correct device.

    Steps:
    - Resize to 224x224
    - Convert to tensor
    - Normalize with ImageNet mean/std
    - Add batch dimension (1, C, H, W)
    - Move to device (CPU/GPU)
    """
    tensor = transform(image)          # shape: (C, H, W)
    tensor = tensor.unsqueeze(0)       # shape: (1, C, H, W)
    tensor = tensor.to(device)
    return tensor

def predict_scene(
        model: torch.nn.Module, image: Image.Image, class_names
) -> Tuple[str, float]:
    """
    Run a forward pass through the model and return:
    - predicted label
    - confidence (softmax probability of the predicted class)
    """
    # 1) Preprocess image into a batch tensor
    device = next(model.parameters()).device
    input_tensor = preprocess_image_to_tensor(image, device)

     # 2) Run model in no_grad mode
    model.eval()
    with torch.no_grad():
        outputs = model(input_tensor)  # shape: (1, num_classes)
    
        # 3) Convert logits to probabilities with softmax
        probs = torch.softmax(outputs, dim=1)  # shape: (1, num_classes)
    
        # 4) Get top class index and its probability
        top_prob, top_idx = torch.max(probs, dim=1)
        top_prob = top_prob.item()
        top_idx = top_idx.item()

    label = class_names[top_idx]
    confidence = round(float(top_prob), 3)

    return label, confidence
