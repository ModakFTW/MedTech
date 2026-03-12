# Prescription Reader — Implementation Plan
### TrOCR + OpenFDA | Step-by-Step Guide

---

## Overview

This document provides a complete, step-by-step implementation plan to build a **Prescription Reader Service** that:
- Accepts an uploaded image of a doctor's handwritten prescription
- Extracts text using **TrOCR** (free, local, no API key needed)
- Validates extracted medicine names using **OpenFDA** (free public API)
- Returns a structured list of identified medicines

**Total Cost: $0** — All tools used are free and open-source.

---

## System Requirements

| Component     | Requirement                        |
|---------------|------------------------------------|
| OS            | Windows 10/11, macOS, or Linux     |
| Python        | 3.9 or above                       |
| RAM           | Minimum 8GB (16GB recommended)     |
| Storage       | At least 5GB free (for AI models)  |
| Internet      | Required for first-time model download and OpenFDA calls |

---

## Project Folder Structure

```
prescription-reader/
│
├── main.py                  ← FastAPI app entry point
├── ocr_engine.py            ← TrOCR logic
├── medicine_validator.py    ← OpenFDA validation logic
├── requirements.txt         ← All Python dependencies
├── test_images/             ← Put test prescription images here
│   └── sample.jpg
└── README.md
```

---

## PHASE 1 — Environment Setup

### Step 1: Install Python

1. Go to https://www.python.org/downloads/
2. Download Python 3.11 (recommended)
3. During install, **check the box** that says "Add Python to PATH"
4. Verify install by opening terminal and running:

```bash
python --version
```

Expected output: `Python 3.11.x`

---

### Step 2: Create Project Folder

```bash
mkdir prescription-reader
cd prescription-reader
```

---

### Step 3: Create a Virtual Environment

A virtual environment keeps your project dependencies isolated.

```bash
# Create the virtual environment
python -m venv venv

# Activate it:
# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

You should see `(venv)` appear at the start of your terminal line.

---

### Step 4: Create requirements.txt

Create a file named `requirements.txt` in your project folder with the following contents:

```
fastapi==0.111.0
uvicorn==0.29.0
python-multipart==0.0.9
transformers==4.40.0
torch==2.3.0
Pillow==10.3.0
requests==2.31.0
opencv-python==4.9.0.80
```

Then install all dependencies:

```bash
pip install -r requirements.txt
```

> **Note:** This will take 5–15 minutes on first run as it downloads PyTorch and Transformers.

---

## PHASE 2 — Building the OCR Engine (TrOCR)

### Step 5: Create ocr_engine.py

Create a file named `ocr_engine.py` with the following code:

```python
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import cv2
import numpy as np

# -------------------------------------------------------
# Load TrOCR model
# This downloads ~1.5GB on first run, then caches locally
# -------------------------------------------------------
print("Loading TrOCR model... (first time may take a few minutes)")
processor = TrOCRProcessor.from_pretrained('microsoft/trocr-base-handwritten')
model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-handwritten')
print("Model loaded successfully.")


def preprocess_image(image_path: str) -> Image.Image:
    """
    Improve image quality before sending to TrOCR.
    Steps: grayscale → denoise → threshold
    """
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError(f"Could not read image at path: {image_path}")

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Remove noise
    denoised = cv2.fastNlMeansDenoising(gray, h=10)

    # Apply adaptive threshold to make text clearer
    thresh = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )

    # Convert back to PIL Image for TrOCR
    return Image.fromarray(thresh).convert("RGB")


def extract_text_from_image(image_path: str) -> str:
    """
    Main function: takes image path, returns extracted text string.
    """
    # Preprocess the image
    image = preprocess_image(image_path)

    # Run TrOCR
    pixel_values = processor(image, return_tensors="pt").pixel_values
    generated_ids = model.generate(pixel_values)
    extracted_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    return extracted_text
```

---

## PHASE 3 — Building the Medicine Validator (OpenFDA)

### Step 6: Create medicine_validator.py

Create a file named `medicine_validator.py` with the following code:

```python
import requests


def search_openfda(medicine_name: str) -> dict:
    """
    Searches OpenFDA for a drug by brand name.
    Free API — no key needed.
    Returns full API response dict, or None if not found.
    """
    url = "https://api.fda.gov/drug/label.json"
    params = {
        "search": f"openfda.brand_name:{medicine_name}",
        "limit": 1
    }

    try:
        response = requests.get(url, params=params, timeout=5)

        if response.status_code == 200:
            data = response.json()
            if data.get("results"):
                return {
                    "found": True,
                    "name": medicine_name,
                    "official_name": data["results"][0]
                        .get("openfda", {})
                        .get("brand_name", [medicine_name])[0],
                    "generic_name": data["results"][0]
                        .get("openfda", {})
                        .get("generic_name", ["Unknown"])[0]
                }

        return {"found": False, "name": medicine_name}

    except requests.exceptions.RequestException as e:
        print(f"OpenFDA API error for '{medicine_name}': {e}")
        return {"found": False, "name": medicine_name, "error": str(e)}


def validate_medicines_from_text(raw_text: str) -> dict:
    """
    Splits extracted OCR text into words,
    checks each word against OpenFDA,
    returns confirmed medicines + all candidates.
    """
    words = raw_text.split()

    # Only check words longer than 3 characters (skip dosages like "mg", "2x")
    candidates = [w.strip(".,;:()") for w in words if len(w.strip(".,;:()")) > 3]

    confirmed_medicines = []
    unrecognized = []

    for word in candidates:
        result = search_openfda(word)
        if result["found"]:
            confirmed_medicines.append({
                "extracted_word": word,
                "official_name": result["official_name"],
                "generic_name": result["generic_name"]
            })
        else:
            unrecognized.append(word)

    return {
        "confirmed_medicines": confirmed_medicines,
        "unrecognized_words": unrecognized,
        "total_candidates_checked": len(candidates)
    }
```

---

## PHASE 4 — Building the API (FastAPI)

### Step 7: Create main.py

Create the main application file `main.py`:

```python
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
import uuid

from ocr_engine import extract_text_from_image
from medicine_validator import validate_medicines_from_text

# -------------------------------------------------------
# Initialize FastAPI app
# -------------------------------------------------------
app = FastAPI(
    title="Prescription Reader API",
    description="Upload a prescription image and get medicine names",
    version="1.0.0"
)

# Allow frontend (any origin) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # Change to your frontend URL in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# Temp folder to save uploaded images
TEMP_DIR = "temp_uploads"
os.makedirs(TEMP_DIR, exist_ok=True)


# -------------------------------------------------------
# Health check endpoint
# -------------------------------------------------------
@app.get("/")
def root():
    return {"status": "Prescription Reader API is running"}


# -------------------------------------------------------
# Main endpoint: Upload prescription image
# -------------------------------------------------------
@app.post("/read-prescription")
async def read_prescription(file: UploadFile = File(...)):
    """
    Upload a prescription image (JPG/PNG).
    Returns: extracted raw text + confirmed medicine names.
    """

    # Validate file type
    allowed_types = ["image/jpeg", "image/png", "image/jpg"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Only JPG and PNG images are accepted."
        )

    # Save file temporarily with unique name
    unique_filename = f"{uuid.uuid4()}_{file.filename}"
    temp_path = os.path.join(TEMP_DIR, unique_filename)

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Step 1: Extract text from image using TrOCR
        raw_text = extract_text_from_image(temp_path)
        print(f"Extracted text: {raw_text}")

        # Step 2: Validate words against OpenFDA
        validation_result = validate_medicines_from_text(raw_text)

        return {
            "success": True,
            "raw_extracted_text": raw_text,
            "medicines": validation_result["confirmed_medicines"],
            "unrecognized_words": validation_result["unrecognized_words"],
            "total_words_checked": validation_result["total_candidates_checked"]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

    finally:
        # Always delete the temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)
```

---

## PHASE 5 — Running the Application

### Step 8: Start the Server

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

You should see:

```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     Started reloader process
Loading TrOCR model...
Model loaded successfully.
```

### Step 9: Test the API in Browser

Open your browser and go to:

```
http://localhost:8000/docs
```

This opens the **automatic Swagger UI** where you can:
1. Click on `POST /read-prescription`
2. Click "Try it out"
3. Upload a prescription image
4. Click "Execute"
5. See the response with extracted medicine names

---

## PHASE 6 — Frontend Integration

### Step 10: Simple HTML Upload Form

Create a file `index.html` anywhere on your machine and open it in a browser:

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Prescription Reader</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 600px; margin: 50px auto; }
    button { background: #0066cc; color: white; padding: 10px 20px; border: none;
             border-radius: 4px; cursor: pointer; font-size: 16px; }
    #result { margin-top: 20px; background: #f0f0f0; padding: 15px; border-radius: 6px; }
    .medicine-tag { display: inline-block; background: #0066cc; color: white;
                    padding: 5px 12px; border-radius: 20px; margin: 4px; }
  </style>
</head>
<body>
  <h2>Prescription Reader</h2>
  <p>Upload a photo of a doctor's handwritten prescription:</p>

  <input type="file" id="fileInput" accept="image/*" />
  <br><br>
  <button onclick="uploadPrescription()">Read Prescription</button>

  <div id="result" style="display:none;"></div>

  <script>
    async function uploadPrescription() {
      const fileInput = document.getElementById('fileInput');
      const resultDiv = document.getElementById('result');

      if (!fileInput.files[0]) {
        alert('Please select an image first.');
        return;
      }

      resultDiv.style.display = 'block';
      resultDiv.innerHTML = 'Processing... please wait';

      const formData = new FormData();
      formData.append('file', fileInput.files[0]);

      try {
        const response = await fetch('http://localhost:8000/read-prescription', {
          method: 'POST',
          body: formData
        });

        const data = await response.json();

        if (data.success) {
          let html = `<strong>Raw Text Extracted:</strong><br>${data.raw_extracted_text}<br><br>`;
          html += `<strong>Medicines Found (${data.medicines.length}):</strong><br>`;

          if (data.medicines.length === 0) {
            html += '<em>No medicines confirmed by OpenFDA.</em>';
          } else {
            data.medicines.forEach(m => {
              html += `<span class="medicine-tag">${m.official_name}</span> `;
            });
          }

          resultDiv.innerHTML = html;
        } else {
          resultDiv.innerHTML = `Error: ${data.detail}`;
        }
      } catch (err) {
        resultDiv.innerHTML = `Request failed: ${err.message}`;
      }
    }
  </script>
</body>
</html>
```

---

## PHASE 7 — Testing

### Step 11: Test with a Sample Image

1. Find or photograph a prescription (or download a sample from the internet)
2. Save it as `test_images/sample.jpg`
3. Upload via the Swagger UI at `http://localhost:8000/docs` or via the HTML form

**Expected API Response:**

```json
{
  "success": true,
  "raw_extracted_text": "Amoxicillin 500mg twice daily Paracetamol 650mg",
  "medicines": [
    {
      "extracted_word": "Amoxicillin",
      "official_name": "AMOXICILLIN",
      "generic_name": "amoxicillin"
    },
    {
      "extracted_word": "Paracetamol",
      "official_name": "PARACETAMOL",
      "generic_name": "acetaminophen"
    }
  ],
  "unrecognized_words": ["500mg", "twice", "daily", "650mg"],
  "total_words_checked": 6
}
```

---

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError` | Dependencies not installed | Run `pip install -r requirements.txt` |
| Model download stuck | Slow internet | Wait, it's ~1.5GB; only happens once |
| `port already in use` | Another process on 8000 | Use `--port 8001` instead |
| Empty extracted text | Poor image quality | Use better-lit, higher-resolution photo |
| OpenFDA returns nothing | Medicine name abbreviated | Full medicine name needed for validation |
| `CORS error` in browser | CORS not configured | Already handled in main.py with CORSMiddleware |

---

## Important Limitations to Know

1. **Accuracy** — TrOCR is good but not perfect for handwriting. Expect 60–75% accuracy on typical doctor handwriting.
2. **OpenFDA covers US drugs only** — If medicines are not in the US drug database, they won't be validated. For Indian medicines, consider using the CDSCO database instead.
3. **Internet required for OpenFDA** — TrOCR runs offline, but OpenFDA validation needs internet.
4. **First startup is slow** — TrOCR model (~1.5GB) downloads once and is cached locally afterward.

---

## Full Command Reference

```bash
# 1. Navigate to project
cd prescription-reader

# 2. Activate virtual environment
source venv/bin/activate          # macOS/Linux
venv\Scripts\activate             # Windows

# 3. Install dependencies (first time only)
pip install -r requirements.txt

# 4. Start the API server
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# 5. Open API docs in browser
# http://localhost:8000/docs
```

---

*Plan prepared for: Prescription OCR Reader Service | Stack: Python · FastAPI · TrOCR · OpenFDA*
