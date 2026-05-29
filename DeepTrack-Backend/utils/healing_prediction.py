import tensorflow as tf
import numpy as np
import cv2

class HealingPredictor:
    def __init__(self, model_path):
        try:
            self.model = tf.keras.models.load_model(model_path, compile=False)
            print(f"✓ LSTM Model loaded")
            print(f"  Model input shape: {self.model.input_shape}")
            print(f"  Model output shape: {self.model.output_shape}")
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None
            # Don't raise, let fallback handle it
        
        self.healing_stages = [
            'Critical - Immediate attention needed',
            'Moderate - Monitor closely', 
            'Good - Healing as expected',
            'Excellent - Rapid healing'
        ]
    
    def predict(self, wound_image):
        """Predict healing status from wound image"""
        # If model failed to load, use fallback
        if self.model is None:
            return self._get_fallback_response(wound_image)
        
        try:
            # Ensure wound_image is valid
            if wound_image is None or wound_image.size == 0:
                return self._get_default_response()
            
            # Resize image to expected size (224x224 based on error)
            resized = cv2.resize(wound_image, (224, 224))
            normalized = resized / 255.0
            
            # Create sequence for TimeDistributed model
            sequence = np.array([[normalized] * 3])  # Shape: (1, 3, 224, 224, 3)
            
            # Make prediction
            prediction = self.model.predict(sequence, verbose=0)
            
            # Process prediction
            if len(prediction.shape) > 1 and prediction.shape[1] > 1:
                predicted_idx = int(np.argmax(prediction[0]))
                confidence = float(prediction[0][predicted_idx])
                healing_score = float(prediction[0][predicted_idx] * 100)
                
                # Ensure index is valid
                if predicted_idx >= len(self.healing_stages):
                    predicted_idx = min(predicted_idx, len(self.healing_stages) - 1)
                
                status = self.healing_stages[predicted_idx]
                
            else:
                # Regression output
                healing_score = float(prediction[0] * 100) if prediction[0] <= 1 else float(prediction[0])
                confidence = 0.75
                predicted_idx = self._score_to_stage(healing_score)
                status = self.healing_stages[predicted_idx]
            
            recommendations = self._get_recommendations(predicted_idx)
            
            return {
                'healing_status': status,
                'confidence': round(confidence, 3),
                'healing_score': round(healing_score, 1),
                'recommendations': recommendations,
                'model_used': 'LSTM'
            }
            
        except Exception as e:
            print(f"LSTM Prediction error: {e}")
            # Fallback to rule-based
            return self._get_fallback_response(wound_image)
    
    def _score_to_stage(self, score):
        """Convert healing score to stage index"""
        if score < 25:
            return 0
        elif score < 50:
            return 1
        elif score < 75:
            return 2
        else:
            return 3
    
    def _get_recommendations(self, stage_idx):
        """Get recommendations based on stage"""
        recommendations = {
            0: [
                "🚨 Seek immediate medical attention",
                "🩹 Do not attempt to treat at home",
                "🏥 Go to emergency room or urgent care",
                "📞 Call your doctor right away"
            ],
            1: [
                "🧼 Clean wound twice daily with saline solution",
                "🩹 Change dressing every 24 hours",
                "👨‍⚕️ Schedule doctor appointment within 3 days",
                "📏 Monitor for signs of infection"
            ],
            2: [
                "✨ Continue regular cleaning routine",
                "🩹 Change dressing every 48 hours",
                "💧 Keep wound moist with appropriate ointment",
                "📅 Follow up with doctor in 1 week"
            ],
            3: [
                "✅ Continue good wound care",
                "🩹 Change dressing as needed",
                "👁️ Monitor until fully healed",
                "💪 Resume normal activities gradually"
            ]
        }
        return recommendations.get(stage_idx, [
            "👨‍⚕️ Consult healthcare provider",
            "📸 Track wound progress",
            "🧼 Maintain good hygiene"
        ])
    
    def _get_fallback_response(self, wound_image):
        """Use rule-based fallback when LSTM fails"""
        # Import here to avoid circular import
        from utils.fallback_healing import FallbackHealingPredictor
        fallback = FallbackHealingPredictor()
        result = fallback.predict(wound_image)
        result['model_used'] = 'Fallback (Rule-based)'
        return result
    
    def _get_default_response(self):
        """Return default response when everything fails"""
        return {
            'healing_status': 'Assessment available',
            'confidence': 0.60,
            'healing_score': 50.0,
            'recommendations': [
                "📸 Please ensure wound is clearly visible",
                "🧼 Keep wound clean and dry",
                "👨‍⚕️ Consult healthcare provider",
                "🔄 Try another photo with better lighting"
            ],
            'model_used': 'Default'
        }
 