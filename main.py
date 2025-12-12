import os
import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO
from sklearn.metrics.pairwise import cosine_similarity
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
import shutil

app = FastAPI()

# Allow your Flutter app to talk to this server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- CONFIGURATION ---
REFERENCE_DIR = "reference_images"
YOLO_PATH = "best.pt"
EXTRACTOR_PATH = "specialized_feature_extractor.h5"

# Your specific thresholds from Classifier.ipynb
THRESHOLDS = {
    'logo': 0.60, 'usage_type': 0.65, 'descriptor': 0.60,
    'dosage': 0.65, 'generic_name': 0.60, 'brand_name': 0.55,
    'barcode_qr': 0.60
}

# --- LOAD MODELS ONCE ---
print("Loading AI Models...")
yolo_model = YOLO(YOLO_PATH)
feature_extractor = tf.keras.models.load_model(EXTRACTOR_PATH, compile=False)
print("Models Ready!")

def get_embedding(img_crop):
    """Resizes and preprocesses crop for EfficientNet"""
    img = cv2.resize(img_crop, (224, 224))
    img = tf.keras.applications.efficientnet.preprocess_input(img)
    return feature_extractor.predict(np.expand_dims(img, axis=0), verbose=0)

@app.post("/verify")
async def verify_medicine(medicine_name: str = Form(...), file: UploadFile = File(...)):
    # 1. Save the incoming file from Flutter
    temp_filename = f"temp_{file.filename}"
    with open(temp_filename, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
# 2. Find the Reference Image
    # Automatically add '_authentic' suffix to match your dataset naming convention
    # Also checks for both .jpg and .JPG just in case
    
    base_name = f"{medicine_name}_authentic"
    ref_img_path = None
    
    for ext in [".jpg", ".jpeg", ".JPG", ".JPEG", ".png"]:
        potential_path = os.path.join(REFERENCE_IMAGES_DIR, base_name + ext)
        if os.path.exists(potential_path):
            ref_img_path = potential_path
            break
    
    if not ref_img_path:
        return {"status": "error", "message": f"Reference image for '{base_name}' not found in backend folder."}
    
    if not os.path.exists(ref_path):
        return {"result": "ERROR", "message": f"Reference image for {medicine_name} not found."}

    try:
        # 3. Run YOLO
        # We use the exact logic from your demo notebook
        ref_results = yolo_model(ref_path, verbose=False)
        test_results = yolo_model(temp_filename, verbose=False)

        # Extract Boxes
        ref_rois = {yolo_model.names[int(box.cls)]: box.xyxy[0].cpu().numpy().astype(int) for box in ref_results[0].boxes}
        test_rois = {yolo_model.names[int(box.cls)]: box.xyxy[0].cpu().numpy().astype(int) for box in test_results[0].boxes}

        # 4. Find Common ROIs
        common_rois = [roi for roi in set(ref_rois.keys()) & set(test_rois.keys()) if roi in THRESHOLDS]

        if not common_rois:
            return {"result": "INCONCLUSIVE", "details": "No matching features found."}

        # 5. Compare Embeddings
        ref_img = cv2.imread(ref_path)
        test_img = cv2.imread(temp_filename)
        
        failed_rois = []
        passed_rois = []

        for roi in common_rois:
            # Crop Reference
            x1, y1, x2, y2 = ref_rois[roi]
            ref_crop = ref_img[y1:y2, x1:x2]
            
            # Crop Test
            x1t, y1t, x2t, y2t = test_rois[roi]
            test_crop = test_img[y1t:y2t, x1t:x2t]

            # Get Similarity
            vec1 = get_embedding(ref_crop)
            vec2 = get_embedding(test_crop)
            score = cosine_similarity(vec1, vec2)[0][0]

            # Check Threshold
            if score >= THRESHOLDS[roi]:
                passed_rois.append({"roi": roi, "score": float(score)})
            else:
                failed_rois.append({"roi": roi, "score": float(score)})

        # 6. Final Verdict Logic (Strict)
        # If ANY key feature fails, it's counterfeit
        if len(failed_rois) > 0:
            verdict = "COUNTERFEIT"
        else:
            verdict = "AUTHENTIC"

        return {
            "result": verdict,
            "passed": passed_rois,
            "failed": failed_rois
        }

    except Exception as e:
        return {"result": "ERROR", "message": str(e)}
    finally:
        # Cleanup
        if os.path.exists(temp_filename):
            os.remove(temp_filename)

# To run: uvicorn main:app --host 0.0.0.0 --port 8000