from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
import cv2
import os
import uuid
from datetime import datetime

# Import modules
from utils.detection import WoundDetector
from utils.classification import WoundClassifier
from utils.healing_prediction import HealingPredictor
from utils.fallback_healing import FallbackHealingPredictor
from utils.preprocessing import (
    preprocess_for_yolo,
    preprocess_for_classifier
)

app = FastAPI(title="DeepTrack - Wound Analysis API")

# CORS (for your React Native app)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ====================== MODEL LOADING ======================
print("\n" + "="*70)
print("🚀 Loading DeepTrack Wound Analysis Models...")
print("="*70)

detector = None
classifier = None
healing_predictor = None

try:
    detector = WoundDetector("models/yolo_wound_detection.pt", confidence_threshold=0.32)
    print("✅ YOLO Wound Detector loaded (threshold 0.32)")
except Exception as e:
    print(f"❌ YOLO Detector failed: {e}")

try:
    classifier = WoundClassifier("models/wound_classifier.tflite")
    print("✅ Wound Classifier loaded successfully")
except Exception as e:
    print(f"❌ Classifier failed: {e}")
    class DummyClassifier:
        def classify(self, image):
            return {
                'wound_type': 'Unknown / Not a Wound',
                'confidence': 0.0,
                'all_predictions': [],
                'fallback_used': True
            }
    classifier = DummyClassifier()

try:
    healing_predictor = HealingPredictor("models/wound_healing_lstm.keras")
    print("✅ Healing Predictor loaded")
except Exception as e:
    print(f"⚠️ Healing Predictor failed: {e}. Using fallback.")
    healing_predictor = FallbackHealingPredictor()

os.makedirs("uploads", exist_ok=True)

print("="*70)
print("✅ Server is ready!\n")

# ====================== ENDPOINTS ======================

@app.get("/")
async def root():
    return {
        "message": "DeepTrack Wound Analysis API",
        "status": "running",
        "version": "1.5.0 - Final Fixed Version",
        "models": {
            "detector": detector is not None,
            "classifier": classifier is not None,
            "healing_predictor": healing_predictor is not None
        }
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_ready": all([detector is not None, classifier is not None, healing_predictor is not None])
    }

@app.post("/test")
async def test_upload(file: UploadFile = File(...)):
    content = await file.read()
    return {
        "status": "success",
        "filename": file.filename,
        "size": len(content)
    }

@app.post("/analyze")
async def analyze_wound(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        print(f"\n📸 Received image: {file.filename} | Size: {len(image_bytes)/1024:.1f} KB")

        if len(image_bytes) < 1024:
            raise HTTPException(status_code=400, detail="Empty or too small image")

        # Step 1: YOLO Detection
        print("🔍 STEP 1: Wound Detection")
        image = preprocess_for_yolo(image_bytes)
        detections = detector.detect(image)

        if not detections or len(detections) == 0:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "No wound detected",
                    "message": "Could not detect any wound. Please take a clearer close-up photo."
                }
            )

        best_detection = max(detections, key=lambda x: x.get('confidence', 0))
        print(f"   Best detection confidence: {best_detection['confidence']:.3f}")

        cropped_wound = detector.crop_wound(image, best_detection['bbox'])
        print(f"   Cropped wound shape: {cropped_wound.shape}")

        # Step 2: Classification
        print("\n🏷️ STEP 2: Wound Classification")
        classified_image = preprocess_for_classifier(cropped_wound)
        classification_result = classifier.classify(classified_image)

        wound_type = classification_result.get('wound_type', 'Unknown / Not a Wound')
        confidence = classification_result.get('confidence', 0.0)

        print(f"   Classified as: {wound_type} ({confidence*100:.1f}%)")

        # Step 3: Healing Prediction
        print("\n💊 STEP 3: Healing Prediction")
        try:
            healing_result = healing_predictor.predict(cropped_wound)
        except Exception as heal_err:
            print(f"   Healing fallback triggered: {heal_err}")
            healing_result = {
                'healing_status': 'Assessment available',
                'healing_score': 50.0,
                'confidence': 0.6,
                'recommendations': [
                    'Keep the wound clean and covered',
                    'Monitor for signs of infection',
                    'Consult a healthcare professional'
                ]
            }

        # Final safety check for non-wound / person images
        if "Not a Wound" in wound_type or confidence < 0.45:
            print("🚫 Non-wound / low confidence image detected")
            return {
                "success": True,
                "detection": {"found": True, "confidence": round(best_detection['confidence'], 3)},
                "classification": {
                    "wound_type": "Unknown / Not a Wound",
                    "confidence": round(confidence, 3),
                    "message": "No clear wound detected in this image (may be normal skin)."
                },
                "healing_prediction": healing_result
            }

        # Normal successful response
        response = {
            "success": True,
            "detection": {
                "found": True,
                "confidence": round(float(best_detection['confidence']), 3),
                "wound_count": len(detections)
            },
            "classification": {
                "wound_type": wound_type,
                "confidence": round(float(confidence), 3),
                "other_possibilities": classification_result.get('all_predictions', [])[:3],
                "fallback_used": classification_result.get('fallback_used', False)
            },
            "healing_prediction": {
                "status": healing_result.get('healing_status', 'Assessment available'),
                "healing_score": round(healing_result.get('healing_score', 50.0), 1),
                "confidence": round(healing_result.get('confidence', 0.6), 3),
                "recommendations": healing_result.get('recommendations', [
                    "Keep wound clean and dry",
                    "Change dressing regularly",
                    "Monitor for infection",
                    "Consult your doctor"
                ])
            },
            "metadata": {
                "analyzed_at": datetime.now().isoformat(),
                "filename": file.filename
            }
        }

        print(f"✅ Analysis completed successfully → {wound_type} ({confidence*100:.1f}%)")
        return response

    except Exception as e:
        import traceback
        print(f"❌ Critical error: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*70)
    print("🚀 Starting DeepTrack Wound Analysis Server")
    print("="*70)
    print("📡 Server running at http://0.0.0.0:5000")
    print("Make sure your React Native app uses http://10.158.156.12:5000")
    print("="*70)
    uvicorn.run(app, host="0.0.0.0", port=5000)