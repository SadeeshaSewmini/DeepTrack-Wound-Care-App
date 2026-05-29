print("=" * 50)
print("Testing Python Environment Setup")
print("=" * 50)

# Test 1: FastAPI
try:
    import fastapi
    print(f"✅ FastAPI version: {fastapi.__version__}")
except Exception as e:
    print(f"❌ FastAPI: {e}")

# Test 2: PyTorch
try:
    import torch
    print(f"✅ PyTorch version: {torch.__version__}")
    print(f"   CPU available: {torch.cpu.is_available()}")
except Exception as e:
    print(f"❌ PyTorch: {e}")

# Test 3: TensorFlow
try:
    import tensorflow as tf
    print(f"✅ TensorFlow version: {tf.__version__}")
except Exception as e:
    print(f"❌ TensorFlow: {e}")

# Test 4: OpenCV
try:
    import cv2
    print(f"✅ OpenCV version: {cv2.__version__}")
except Exception as e:
    print(f"❌ OpenCV: {e}")

# Test 5: Ultralytics
try:
    from ultralytics import YOLO
    print(f"✅ Ultralytics YOLO imported")
except Exception as e:
    print(f"❌ Ultralytics: {e}")

# Test 6: NumPy
try:
    import numpy as np
    print(f"✅ NumPy version: {np.__version__}")
except Exception as e:
    print(f"❌ NumPy: {e}")

print("=" * 50)
print("Setup check complete!")
print("=" * 50)