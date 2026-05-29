import numpy as np
import cv2
from utils.classification import WoundClassifier

# Test classifier
print("="*50)
print("Testing Classifier Loading")
print("="*50)

classifier = WoundClassifier("models/wound_classifier.tflite")

if classifier.interpreter is not None:
    print("\n✅ Model loaded successfully!")
    print(f"   Input shape: {classifier.input_details[0]['shape']}")
    print(f"   Output shape: {classifier.output_details[0]['shape']}")
else:
    print("\n❌ Model failed to load!")

# Test with a sample image
print("\n" + "="*50)
print("Testing with sample image")
print("="*50)

# Create a dummy test image
test_image = np.random.rand(224, 224, 3).astype(np.float32)
test_image = np.expand_dims(test_image, axis=0)

result = classifier.classify(test_image)
print(f"\nResult: {result['wound_type']}")
print(f"Confidence: {result['confidence']}")
print(f"Fallback used: {result.get('fallback_used', False)}")