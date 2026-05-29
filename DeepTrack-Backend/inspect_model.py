import tensorflow as tf
import os

print("="*50)
print("Model Inspector")
print("="*50)

model_path = "models/wound_healing_lstm.keras"

if not os.path.exists(model_path):
    print(f"❌ Model not found at {model_path}")
    print("   Please copy your LSTM model to the models folder")
    exit()

print(f"📁 Loading model from: {model_path}")
print()

try:
    model = tf.keras.models.load_model(model_path, compile=False)
    
    print("✅ Model loaded successfully!")
    print(f"\n📐 Input shape: {model.input_shape}")
    print(f"📐 Output shape: {model.output_shape}")
    
    print("\n📊 Model Summary:")
    model.summary()
    
    print("\n💡 Interpretation:")
    if len(model.input_shape) == 5:
        print("   This is a TimeDistributed CNN model expecting video/image sequences")
        print(f"   Expected: (batch, timesteps, height, width, channels)")
        print(f"   Your model expects: {model.input_shape}")
    elif len(model.input_shape) == 4:
        print("   This is a standard CNN model expecting single images")
    else:
        print(f"   Model has {len(model.input_shape)} dimensions")
        
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("\n   This is expected if the model format is incompatible.")
    print("   The fallback predictor will be used instead.")