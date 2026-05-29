import cv2
import numpy as np
from ultralytics import YOLO
import tensorflow as tf

# Load models
print("="*50)
print("Testing Complete Wound Analysis Pipeline")
print("="*50)

# Load YOLO
print("\n1. Loading YOLO model...")
yolo_model = YOLO("models/yolo_wound_detection.pt")
print("   ✅ YOLO loaded")

# Load Classifier
print("\n2. Loading Classifier...")
classifier = tf.lite.Interpreter(model_path="models/wound_classifier.tflite")
classifier.allocate_tensors()
print("   ✅ Classifier loaded")

# Get classifier details
input_details = classifier.get_input_details()
output_details = classifier.get_output_details()
print(f"   Input shape: {input_details[0]['shape']}")
print(f"   Output shape: {output_details[0]['shape']}")

wound_types = ['Bruises', 'Diabetic Ulcers', 'Infectious Wounds', 'Pressure Wounds', 'Surgical Wounds']

# Test image
image_path = "test_wound.jpg"
image = cv2.imread(image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
print(f"\n3. Testing with image: {image_path}")
print(f"   Image size: {image.shape[1]}x{image.shape[0]} pixels")

# Run YOLO detection
print("\n4. Running YOLO detection...")
results = yolo_model(image, conf=0.10)

detections = []
for r in results:
    boxes = r.boxes
    if boxes is not None:
        for box in boxes:
            confidence = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()
            detections.append({
                'bbox': [int(x) for x in xyxy],
                'confidence': confidence
            })

print(f"   Found {len(detections)} detection(s)")

# Process each detection
for i, det in enumerate(detections):
    print(f"\n   Processing Detection {i+1}:")
    print(f"     Confidence: {det['confidence']:.3f}")
    
    # Crop wound
    x1, y1, x2, y2 = det['bbox']
    cropped = image[y1:y2, x1:x2]
    print(f"     Cropped size: {cropped.shape[1]}x{cropped.shape[0]}")
    
    # Resize for classifier
    if cropped.size > 0:
        resized = cv2.resize(cropped, (224, 224))
        normalized = resized / 255.0
        input_data = np.expand_dims(normalized, axis=0).astype(np.float32)
        
        # Run classification
        classifier.set_tensor(input_details[0]['index'], input_data)
        classifier.invoke()
        output = classifier.get_tensor(output_details[0]['index'])
        
        # Get prediction
        probs = output[0]
        predicted_idx = np.argmax(probs)
        confidence = probs[predicted_idx]
        
        print(f"     Classification result:")
        print(f"       Predicted: {wound_types[predicted_idx]}")
        print(f"       Confidence: {confidence:.3f} ({confidence*100:.1f}%)")
        print(f"       All probabilities:")
        for j, (wt, prob) in enumerate(zip(wound_types, probs)):
            print(f"         {wt}: {prob:.3f} ({prob*100:.1f}%)")
    else:
        print("     ❌ Cropped region is empty")

# Save annotated image
annotated = results[0].plot()
cv2.imwrite("test_output_full.jpg", cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
print("\n💾 Annotated image saved as: test_output_full.jpg")
print("\n" + "="*50)
print("Test Complete!")
print("="*50)