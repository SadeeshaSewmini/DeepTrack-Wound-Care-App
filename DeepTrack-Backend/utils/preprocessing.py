import cv2
import numpy as np

def preprocess_for_yolo(image_bytes):
    """Convert uploaded image to format suitable for YOLO with enhancement"""
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode image")
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize if image is too small
    h, w = img.shape[:2]
    if h < 300 or w < 300:
        print(f"   Image too small ({w}x{h}), resizing...")
        scale = max(300/h, 300/w)
        new_h, new_w = int(h * scale), int(w * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        print(f"   Resized to {new_w}x{new_h}")
    
    # Enhance contrast using CLAHE
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    enhanced = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
    
    # Slight sharpening
    kernel = np.array([[-0.5, -0.5, -0.5],
                       [-0.5,  5.0, -0.5],
                       [-0.5, -0.5, -0.5]])
    enhanced = cv2.filter2D(enhanced, -1, kernel)
    
    return enhanced


def preprocess_for_classifier(cropped_wound):
    """Fixed & Improved preprocessing to match Google Colab training"""
    if cropped_wound is None:
        raise ValueError("Cropped wound image is None")
    
    # Step 1: Resize to 224x224 (standard for most CNNs)
    resized = cv2.resize(cropped_wound, (224, 224), interpolation=cv2.INTER_AREA)
    
    # Step 2: VERY IMPORTANT - Convert BGR to RGB (if needed)
    # YOLO returns RGB, but cv2 operations might change it
    if len(resized.shape) == 3 and resized.shape[2] == 3:
        resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    
    # Step 3: Normalize to [0, 1] range (this is crucial)
    normalized = resized.astype(np.float32) / 255.0
    
    # Step 4: Add batch dimension (shape: 1, 224, 224, 3)
    input_tensor = np.expand_dims(normalized, axis=0)
    
    print(f"   Classifier preprocess shape: {input_tensor.shape}, dtype: {input_tensor.dtype}, max: {input_tensor.max():.4f}")
    
    return input_tensor


def preprocess_for_lstm(cropped_wound, target_size=(224, 224)):
    """Preprocess for LSTM healing prediction"""
    if cropped_wound is None:
        raise ValueError("Cropped wound image is None")
    
    resized = cv2.resize(cropped_wound, target_size, interpolation=cv2.INTER_AREA)
    
    # Convert to RGB
    if len(resized.shape) == 3 and resized.shape[2] == 3:
        resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    
    normalized = resized.astype(np.float32) / 255.0
    return normalized


def create_sequence_for_lstm(image, num_timesteps=3):
    """Create sequence for LSTM"""
    sequence = []
    base = preprocess_for_lstm(image)
    
    for i in range(num_timesteps):
        frame = base.copy()
        if i > 0:
            # Add small variation
            noise = np.random.normal(0, 0.015, frame.shape)
            frame = np.clip(frame + noise, 0, 1)
        sequence.append(frame)
    
    return np.array([sequence])  # Shape: (1, timesteps, 224, 224, 3)


def extract_features_for_lstm(wound_image):
    """Extract handcrafted features"""
    if wound_image is None:
        return np.zeros((1, 1, 5), dtype=np.float32)
    
    gray = cv2.cvtColor(wound_image, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
    area = np.sum(binary > 0)
    
    mean_red = np.mean(wound_image[:,:,0])
    mean_green = np.mean(wound_image[:,:,1])
    mean_blue = np.mean(wound_image[:,:,2])
    
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / area if area > 0 else 0
    
    features = np.array([area, mean_red, mean_green, mean_blue, edge_density])
    return features.reshape(1, 1, -1)