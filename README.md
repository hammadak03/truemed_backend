
# 🛡️ TrueMed Backend: AI-Powered Medicine Verification API

![Python](https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.95-009688?style=for-the-badge&logo=fastapi)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10-FF6F00?style=for-the-badge&logo=tensorflow)
![YOLOv8](https://img.shields.io/badge/YOLO-v8-blueviolet?style=for-the-badge)
![Docker](https://img.shields.io/badge/Docker-Enabled-2496ED?style=for-the-badge&logo=docker)

> **The intelligent "brain" behind TrueMed — a system designed to combat counterfeit pharmaceuticals using Computer Vision and Deep Metric Learning.**

---

## 📖 Overview

The **TrueMed Backend** is a high-performance REST API built with **FastAPI**. It processes images of medicine packaging uploaded by the mobile app, analyzing them against a database of authentic references to detect counterfeits.

Unlike simple image matching, this system uses a **multi-stage AI pipeline** to verify specific security features (logos, text fonts) with high precision, ensuring that even high-quality fakes are detected.

---

## 🧠 How It Works (The AI Pipeline)

The system does not just "look" at the image; it understands the packaging structure.

1. **Preprocessing**  
   Incoming images are normalized and mapped to the correct reference image using fuzzy string matching.

2. **Object Detection (YOLOv8)**  
   A custom-trained YOLO model detects specific **Regions of Interest (ROIs)** on the packaging:
   - *Brand Name*
   - *Generic Name*
   - *Dosage*
   - *Descriptor*
   - *Usage Type*
   - *Manufacture Logo*
   - *Barcode / QR Code*

3. **Feature Extraction (EfficientNet)**  
   Each detected ROI is cropped and passed through a specialized **EfficientNet** model (feature extractor) to generate high-dimensional embeddings.

4. **Deep Metric Learning**  
   The system calculates **Cosine Similarity** between the user's scan and authentic reference embeddings.

5. **Verdict Logic**  
   If similarity scores for key features drop below strict thresholds, the product is flagged as **COUNTERFEIT**.

---

## 🚀 Key Features

- **⚡ Fast Inference:** Powered by `uvicorn` and optimized TensorFlow binaries.
- **🔍 Granular Analysis:** Verifies specific parts of the packaging (e.g., checking if the *font* of the dosage is correct).
- **📂 Dynamic Reference System:** Automatically detects new medicines added to the `reference_images/` directory without restarting the server.
- **☁️ Cloud Ready:** Dockerized for deployment on Hugging Face Spaces or any container orchestration platform.
- **🛡️ Robust Error Handling:** Handles case-sensitivity issues and missing file extensions gracefully.

---

## 🛠️ Tech Stack

- **Framework:** FastAPI (Python 3.10)
- **Object Detection:** Ultralytics YOLOv8
- **Feature Extraction:** TensorFlow / Keras (EfficientNet)
- **Math & Processing:** NumPy, Scikit-learn, OpenCV
- **Deployment:** Docker, Uvicorn

---

## 🔌 API Endpoints

### 1. `POST /verify`

**Description:**  
Accepts an image and medicine name, runs the AI pipeline, and returns an authenticity verdict.

**Request Body (`multipart/form-data`):**
- `file`: Image file
- `medicine_name`: String (e.g., `"Panadol"`)

**Response Example:**
```json
{
  "status": "success",
  "verdict": "COUNTERFEIT",
  "passed_rois": 5,
  "total_rois": 6,
  "details": [
    { "roi": "logo", "status": "PASS", "score": 0.98 },
    { "roi": "dosage", "status": "FAIL", "score": 0.45 }
  ]
}
```

### 2. `GET /medicines`

**Description:**  
Returns a list of all medicines currently supported by the system.

**Response Example:**
```json
{
  "status": "success",
  "medicines": ["Panadol", "Brufen", "Augmentin", "Aspirin"]
}
```

## 💻 Local Setup & Installation
### 1. Clone the Repository
```bash
git clone https://github.com/your-username/truemed-backend.git
cd truemed-backend
```
### 2. Create a Virtual Environment
```bash
python -m venv venv
```
#### Windows
```bash
venv\Scripts\activate
```

#### macOS / Linux
```bash
source venv/bin/activate
```
### 3. Install Dependencies
```
pip install -r requirements.txt
```
### 4. Run the Server
```
uvicorn main:app --reload
```

Access the Swagger UI at:
```
http://127.0.0.1:8000/docs
```

## 🐳 Docker Deployment

Build and run the container locally or on a server:

### Build the image
```
docker build -t truemed-backend .
```
### Run the container
```
docker run -p 7860:7860 truemed-backend
```
## 📂 Project Structure
```
📦 truemed-backend
 ┣ 📂 reference_images                   # Authentic packaging images
 ┣ 📜 best.pt                            # Trained YOLOv8 model
 ┣ 📜 specialized_feature_extractor.h5   # Feature extractor model
 ┣ 📜 main.py                            # FastAPI application
 ┣ 📜 Dockerfile                         # Container configuration
 ┣ 📜 requirements.txt                   # Python dependencies
 ┗ 📜 README.md                          # You are here
```


## 📜 License

This project is released under an **Academic Non-Commercial License**.  
Commercial use is strictly prohibited without prior permission.

See the [LICENSE](LICENSE) file for full terms.

<p align="center">
  Backend component of a Final Year Project (FYP) developed in partial fulfillment of the requirements for the Bachelor of Computer Systems Engineering (2025)
</p>
