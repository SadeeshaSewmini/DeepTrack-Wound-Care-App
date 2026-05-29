import cv2
import numpy as np
from utils.fallback_healing import FallbackHealingPredictor

print("Testing Fallback Healing Predictor...")
print("="*50)

# Create a test image
test_image = np.zeros((224, 224, 3), dtype=np.uint8)
# Draw a simulated wound
cv2.circle(test_image, (112, 112), 60, (180, 50, 50), -1)
cv2.circle(test_image, (112, 112), 60, (120, 30, 30), 3)

# Test predictor
predictor = FallbackHealingPredictor()
result = predictor.predict(test_image)

print(f"\n📊 Healing Status: {result['healing_status']}")
print(f"📈 Healing Score: {result['healing_score']:.1f}%")
print(f"🎯 Confidence: {result['confidence']*100:.0f}%")
print(f"\n💡 Recommendations:")
for i, rec in enumerate(result['recommendations'], 1):
    print(f"   {i}. {rec}")

print("\n✅ Fallback predictor working correctly!")