import os
import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO
from sklearn.metrics.pairwise import cosine_similarity
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import shutil

app = FastAPI()

# --- CONFIGURATION ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

REFERENCE_IMAGES_DIR = "reference_images"
YOLO_PATH = "best.pt"
EXTRACTOR_PATH = "specialized_feature_extractor.h5"

THRESHOLDS = {
    'logo': 0.60, 'usage_type': 0.65, 'descriptor': 0.60,
    'dosage': 0.65, 'generic_name': 0.60, 'brand_name': 0.55,
    'barcode_qr': 0.60
}

# --- LOAD MODELS ---
print("Loading AI Models...")
yolo_model = YOLO(YOLO_PATH)
feature_extractor = tf.keras.models.load_model(EXTRACTOR_PATH, compile=False)
print("Models Ready!")

def get_embedding(img_crop):
    """Resizes and preprocesses crop for EfficientNet"""
    img = cv2.resize(img_crop, (224, 224))
    img = tf.keras.applications.efficientnet.preprocess_input(img)
    return feature_extractor.predict(np.expand_dims(img, axis=0), verbose=0)

@app.get("/medicines")
async def get_medicines():
    try:
        if not os.path.exists(REFERENCE_IMAGES_DIR):
            return {"status": "error", "medicines": []}

        files = os.listdir(REFERENCE_IMAGES_DIR)
        medicine_names = set() # Use a set to avoid duplicates

        for f in files:
            # Only process image files
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                # Logic: "Panadol_authentic.jpg" -> "Panadol"
                # 1. Remove extension
                name = os.path.splitext(f)[0]
                # 2. Remove "_authentic" suffix if present
                if "_authentic" in name:
                    name = name.replace("_authentic", "")
                
                medicine_names.add(name)

        return {
            "status": "success", 
            "medicines": sorted(list(medicine_names))
        }
    except Exception as e:
        return {"status": "error", "message": str(e), "medicines": []}

@app.post("/verify")
async def verify_medicine(medicine_name: str = Form(...), file: UploadFile = File(...)):
    temp_filename = f"temp_{file.filename}"
    
    try:
        # 1. Save the incoming file
        with open(temp_filename, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # 2. BULLETPROOF FILE FINDER
        if not os.path.exists(REFERENCE_IMAGES_DIR):
            return JSONResponse(content={"status": "error", "message": "Server Error: reference_images folder missing"}, status_code=500)

        ref_img_path = None
        
        # Generate all possible logical names with EVERY extension variation
        extensions = [".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"]
        possible_names = []
        
        # Variation A: Exact Name + Ext (e.g. "Panadol.JPG")
        for ext in extensions:
            possible_names.append(medicine_name + ext)
            
        # Variation B: Name + _authentic + Ext (e.g. "Panadol_authentic.JPG")
        for ext in extensions:
            possible_names.append(medicine_name + "_authentic" + ext)

        # Check them one by one
        for name in possible_names:
            temp_path = os.path.join(REFERENCE_IMAGES_DIR, name)
            if os.path.exists(temp_path):
                ref_img_path = temp_path
                break
        
        # If STILL not found, try a "Fuzzy Search" inside the directory
        # This catches cases where casing might be weird (e.g. "panadol" vs "Panadol")
        if not ref_img_path:
            all_files = os.listdir(REFERENCE_IMAGES_DIR)
            target_clean = medicine_name.lower().replace(" ", "")
            
            for fname in all_files:
                # Clean up the filename from disk to compare
                fname_clean = fname.lower().replace(" ", "").replace("_authentic", "").split(".")[0]
                
                if target_clean == fname_clean:
                    ref_img_path = os.path.join(REFERENCE_IMAGES_DIR, fname)
                    break

        # If absolutely nothing worked:
        if not ref_img_path:
            existing_files = os.listdir(REFERENCE_IMAGES_DIR)
            print(f"FAILED to find: {medicine_name}")
            return JSONResponse(content={
                "status": "error", 
                "message": f"Reference image for '{medicine_name}' not found. Check server logs for file list."
            }, status_code=404)

        # 3. Run YOLO
        ref_results = yolo_model(ref_img_path, verbose=False) 
        test_results = yolo_model(temp_filename, verbose=False)

        # Extract Boxes
        if not ref_results[0].boxes or not test_results[0].boxes:
             return JSONResponse(content={"status": "success", "verdict": "INCONCLUSIVE", "message": "No packaging features detected."}, status_code=200)

        ref_rois = {yolo_model.names[int(box.cls)]: box.xyxy[0].cpu().numpy().astype(int) for box in ref_results[0].boxes}
        test_rois = {yolo_model.names[int(box.cls)]: box.xyxy[0].cpu().numpy().astype(int) for box in test_results[0].boxes}

        # 4. Find Common ROIs
        common_rois = [roi for roi in set(ref_rois.keys()) & set(test_rois.keys()) if roi in THRESHOLDS]

        if not common_rois:
            return JSONResponse(content={
                "status": "success", 
                "verdict": "INCONCLUSIVE",
                "passed_rois": 0,
                "total_rois": 0,
                "message": "No common features found."
            })

        # 5. Compare Embeddings
        ref_img = cv2.imread(ref_img_path)
        test_img = cv2.imread(temp_filename)
        
        passed_count = 0
        failed_count = 0
        details = []

        for roi in common_rois:
            x1, y1, x2, y2 = ref_rois[roi]
            ref_crop = ref_img[y1:y2, x1:x2]
            
            x1t, y1t, x2t, y2t = test_rois[roi]
            test_crop = test_img[y1t:y2t, x1t:x2t]

            vec1 = get_embedding(ref_crop)
            vec2 = get_embedding(test_crop)
            score = float(cosine_similarity(vec1, vec2)[0][0])
            
            required_score = THRESHOLDS.get(roi, 0.5)
            status = "PASS" if score >= required_score else "FAIL"
            
            if status == "PASS":
                passed_count += 1
            else:
                failed_count += 1
                
            details.append({"roi": roi, "score": score, "status": status})

        # 6. Final Verdict
        if failed_count > 0:
            verdict = "COUNTERFEIT"
        else:
            verdict = "AUTHENTIC"

        return {
            "status": "success",
            "verdict": verdict,
            "passed_rois": passed_count,
            "total_rois": len(common_rois),
            "details": details
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(content={"status": "error", "message": str(e)}, status_code=500)

    finally:
        if os.path.exists(temp_filename):
            os.remove(temp_filename)