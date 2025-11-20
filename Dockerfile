# ===============================
# 1) Base Python image (small)
# ===============================
FROM python:3.10-slim

# ===============================
# 2) Set working directory
# ===============================
WORKDIR /app

# ===============================
# 3) Install system dependencies
# ===============================
# Pillow sometimes needs libjpeg, so we install it
RUN apt-get update && apt-get install -y \
    libjpeg-dev \
    && rm -rf /var/lib/apt/lists/*

# ===============================
# 4) Copy requirements and install
# ===============================
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ===============================
# 5) Copy application code & model
# ===============================
COPY app ./app
COPY models ./models

# ===============================
# 6) Expose port 8000 (FastAPI)
# ===============================
EXPOSE 8000

# ===============================
# 7) Start the FastAPI server
# ===============================
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]