from ultralytics import YOLO
import numpy as np

class WoundDetector:
    def __init__(self, model_path, confidence_threshold=0.05):
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        print(f"✅ YOLO Wound Detector loaded (confidence threshold: {confidence_threshold})")
        print("   NOTE: Now using REAL YOLO detections → red square will surround the actual wound")
        
    def detect(self, image):
        """Return the REAL YOLO wound detection (no more forced full-image square)"""
        if image is None:
            raise ValueError("Received None image in detect()")
        
        h, w = image.shape[:2]
        print(f"   Image size: {w}x{h}")
        
        # Run YOLO
        results = self.model(image)
        boxes = results[0].boxes if results and results[0].boxes is not None else None
        
        print(f"   YOLO raw detections found: {len(boxes) if boxes is not None else 0}")
        
        valid_detections = []
        
        if boxes is not None:
            for i, box in enumerate(boxes):
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].tolist()   # [x1, y1, x2, y2]
                print(f"   YOLO box {i+1}: conf={conf:.3f}, bbox={xyxy}")
                
                if conf >= self.confidence_threshold:
                    valid_detections.append({
                        'bbox': [int(x) for x in xyxy],   # convert to int for safety
                        'confidence': conf,
                        'area': (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]),
                        'size_ratio': 1.0
                    })
        
        if valid_detections:
            # Return the best detection (highest confidence)
            best = max(valid_detections, key=lambda x: x['confidence'])
            print(f"   ✅ Using best real detection → bbox={best['bbox']} (conf={best['confidence']:.3f})")
            return [best]
        else:
            # Fallback only if nothing is detected
            print("   ⚠️  No confident detection found → falling back to full image")
            full_bbox = [0, 0, w, h]
            return [{
                'bbox': full_bbox,
                'confidence': 1.0,
                'area': w * h,
                'size_ratio': 1.0
            }]
    
    def crop_wound(self, image, bbox):
        """Crop to the actual detected wound area (better for classification)"""
        if bbox is None or len(bbox) != 4:
            print("   ⚠️  Invalid bbox → returning full image")
            return image
        
        x1, y1, x2, y2 = map(int, bbox)
        # Safety: clamp to image bounds
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(image.shape[1], x2)
        y2 = min(image.shape[0], y2)
        
        cropped = image[y1:y2, x1:x2]
        print(f"   ✅ Cropped wound area: {x2-x1}x{y2-y1} from bbox={bbox}")
        return cropped