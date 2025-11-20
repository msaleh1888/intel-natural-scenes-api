# Intel Natural Scenes API

A production-style FastAPI service that serves a fine‑tuned ResNet18 model trained on the Intel Natural Scenes dataset (6 outdoor scene categories). This project demonstrates the full workflow expected from an AI Engineer:  
**model → preprocessing → inference → API → Docker container**.

The service accepts an uploaded image, preprocesses it consistently with training, runs inference using a PyTorch model, and returns the predicted scene label with a confidence score.

---

## Features

- **FastAPI inference API**
  - `/predict` endpoint for image classification
  - `/health` endpoint for service health checks
  - Swagger UI automatically generated at `/docs`

- **Real PyTorch Model**
  - ResNet18 fine‑tuned on 6 classes:
    - buildings, forest, glacier, mountain, sea, street

- **Clean Architecture**
  - Clear separation of API logic, model loading, and preprocessing utilities

- **Dockerized**
  - Fully containerized service ready for deployment to cloud platforms or local testing

---

## 🗂 Project Structure

```
Intel_Natural_Scenes_API/
│
├── app/
│   ├── main.py           # FastAPI app + endpoints
│   ├── model_loader.py   # Loads and prepares the trained PyTorch model
│   └── utils.py          # Image preprocessing + inference helpers
│
├── models/
│   └── intel_resnet18.pt # Trained model checkpoint (copied from classifier project)
│
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## How the API Works

### 1. Model loading at startup
When the API starts:
- Loads the trained `.pt` checkpoint  
- Reconstructs the ResNet18 architecture  
- Loads weights and class labels  
- Moves model to CPU or GPU  
- Sets `eval()` mode  

### 2. Inference pipeline
When a request hits `/predict`:
1. User uploads an image  
2. Image converted to RGB via Pillow  
3. Preprocessing: resize → tensor → normalize  
4. Forward pass through the model  
5. Softmax → confidence scores  
6. Highest‑probability label returned as JSON  

---

##  Running Locally

Create a virtual environment (recommended):

```bash
python -m venv venv
source .venv/Scripts/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the API:

```bash
uvicorn app.main:app --reload
```

Open the interactive docs:

```
http://127.0.0.1:8000/docs
```

---

## Running with Docker

Build the image:

```bash
docker build -t intel-scenes-api .
```

Run the container:

```bash
docker run -p 8000:8000 intel-scenes-api
```

Visit:

```
http://localhost:8000/docs
```

---

## Generating the Trained Model (ResNet18)

The model used in this API is trained in a separate repository:

👉 **Intel Natural Scenes Classifier (Training Project)**  
*https://github.com/msaleh1888/intel-natural-scenes-resnet18*

Copy intel-natural-scenes-resnet18/models/intel_resnet18.pt into this API project:

```
Intel_Natural_Scenes_API/models/intel_resnet18.pt
```

Once copied, the API will automatically load it on startup.

---

## Example Prediction Response

```json
{
  "filename": "sample.jpg",
  "width": 300,
  "height": 300,
  "predicted_label": "forest",
  "confidence": 0.973
}
```

—
Mahmoud Saleh

