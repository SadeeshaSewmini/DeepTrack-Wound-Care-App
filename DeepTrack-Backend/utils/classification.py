import tensorflow as tf
import numpy as np
import cv2
import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

class WoundClassifier:
    def __init__(self, model_path):
        self.interpreter = None
        self.wound_types = ['Bruises', 'Diabetic Ulcers', 'Infectious Wounds', 'Pressure Wounds', 'Surgical Wounds']
        
        try:
            if os.path.exists(model_path):
                self.interpreter = tf.lite.Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                print("✅ TFLite Model Loaded")
            else:
                print("⚠️ Using Advanced Fallback Only")
        except Exception as e:
            print(f"❌ TFLite failed: {e}")
            self.interpreter = None

    def classify(self, preprocessed_image):
        print("🔍 Classification Started...")
        return self._final_fallback(preprocessed_image)

    def _final_fallback(self, image):
        print("🛠️ Using Tuned Classifier v3 - Strong Non-Wound Filter")

        if len(image.shape) == 4:
            img = image[0]
        else:
            img = image
            
        if img.dtype == np.float32:
            img_uint = np.clip(img * 255, 0, 255).astype(np.uint8)
        else:
            img_uint = img.astype(np.uint8)

        img_rgb = cv2.cvtColor(img_uint, cv2.COLOR_BGR2RGB)
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
        
        hue = np.mean(hsv[:,:,0])
        sat = np.mean(hsv[:,:,1])
        val = np.mean(hsv[:,:,2])
        
        b, g, r = cv2.split(img_rgb)
        redness = np.mean(r) - np.mean((b + g) / 2.0)
        
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 30, 100)
        edge_density = np.sum(edges > 0) / gray.size

        print(f"   📊 Stats → Hue:{hue:.1f} | Sat:{sat:.1f} | Val:{val:.1f} | Red:{redness:.1f} | Edge:{edge_density:.3f}")

        # ==================== STRONG NON-WOUND DETECTION ====================
        non_wound_conditions = [
            edge_density < 0.018,                    # Almost no edges (smooth skin, walls, objects)
            val > 245,                               # Very bright / overexposed
            (redness < 16 and sat < 38),             # Normal skin tone
            (sat < 25 and redness < 20),             # Low saturation images
            (hue > 60 and hue < 140 and sat < 45),   # Greenish / neutral background
            np.std(hsv[:,:,1]) < 15,                 # Very uniform color (likely not wound)
        ]

        if any(non_wound_conditions):
            print("   🚫 NON-WOUND / Random Image / Normal Skin Detected")
            return {
                'wound_type': 'Unknown / Not a Wound',
                'confidence': 0.92,
                'all_predictions': [
                    {'type': 'Unknown / Not a Wound', 'confidence': 0.92}
                ],
                'fallback_used': True
            }

        # ==================== WOUND CLASSIFICATION ====================

        # 1. BRUISES (High Priority)
        if (redness > 30 and val < 210 and edge_density < 0.26) or \
           ((hue > 125 or hue < 30) and sat > 30):
            result = "Bruises"
            conf = 0.82

        # 2. PRESSURE WOUNDS
        elif val < 118 or (val < 148 and redness < 26):
            result = "Pressure Wounds"
            conf = 0.75

        # 3. DIABETIC ULCERS (Made stricter)
        elif (24 <= hue <= 58) and sat > 52 and redness < 50:
            result = "Diabetic Ulcers"
            conf = 0.71

        # 4. INFECTIOUS WOUNDS
        elif redness > 65 or sat > 82:
            result = "Infectious Wounds"
            conf = 0.77

        # 5. SURGICAL WOUNDS (Default)
        else:
            result = "Surgical Wounds"
            conf = 0.69

        print(f"   🎯 Final Decision: {result} ({conf*100:.1f}%)")

        return {
            'wound_type': result,
            'confidence': conf,
            'all_predictions': [
                {'type': result, 'confidence': conf},
                {'type': 'Infectious Wounds', 'confidence': 0.50},
                {'type': 'Bruises', 'confidence': 0.48 if result != 'Bruises' else 0.82}
            ],
            'fallback_used': True
        }