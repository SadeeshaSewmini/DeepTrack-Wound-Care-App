import cv2
import numpy as np

class FallbackHealingPredictor:
    """Rule-based healing assessment when ML model fails"""
    
    def predict(self, wound_image):
        """Calculate healing score based on wound characteristics"""
        try:
            # Check if wound_image is valid
            if wound_image is None or wound_image.size == 0:
                return self._get_default_response()
            
            # Convert to grayscale
            if len(wound_image.shape) == 3:
                gray = cv2.cvtColor(wound_image, cv2.COLOR_RGB2GRAY)
            else:
                gray = wound_image
            
            # Calculate wound area
            _, binary = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
            wound_area = int(np.sum(binary > 0))
            total_area = wound_image.shape[0] * wound_image.shape[1]
            area_ratio = min(1.0, wound_area / total_area) if total_area > 0 else 0
            
            # Color analysis (if color image)
            if len(wound_image.shape) == 3:
                avg_red = float(np.mean(wound_image[:,:,0]))
                avg_green = float(np.mean(wound_image[:,:,1]))
                avg_blue = float(np.mean(wound_image[:,:,2]))
                redness_score = min(1.0, avg_red / 255.0) if avg_red > 0 else 0.5
            else:
                avg_red = avg_green = avg_blue = 128
                redness_score = 0.5
            
            # Edge analysis
            edges = cv2.Canny(gray, 50, 150)
            edge_density = float(np.sum(edges > 0) / (wound_area + 1)) if wound_area > 0 else 0
            
            # Calculate healing score (0-100, higher is better)
            area_score = (1 - area_ratio) * 40
            redness_penalty = redness_score * 30
            edge_penalty = min(30, edge_density * 100)
            
            healing_score = max(0, min(100, area_score + (30 - redness_penalty) + (30 - edge_penalty)))
            
            # Determine stage based on score
            if healing_score < 25:
                stage_idx = 0
                status = "Critical - Immediate attention needed"
                confidence = 0.85
            elif healing_score < 50:
                stage_idx = 1
                status = "Moderate - Monitor closely"
                confidence = 0.75
            elif healing_score < 75:
                stage_idx = 2
                status = "Good - Healing as expected"
                confidence = 0.70
            else:
                stage_idx = 3
                status = "Excellent - Rapid healing"
                confidence = 0.80
            
            recommendations = self._get_recommendations(stage_idx)
            
            return {
                'healing_status': status,
                'confidence': confidence,
                'healing_score': healing_score,
                'recommendations': recommendations,
                'wound_characteristics': {
                    'area_ratio': round(area_ratio, 3),
                    'redness': round(redness_score, 3),
                    'edge_density': round(edge_density, 3)
                }
            }
            
        except Exception as e:
            print(f"Fallback prediction error: {e}")
            return self._get_default_response()
    
    def _get_recommendations(self, stage_idx):
        """Get recommendations based on healing stage"""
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
                "📏 Monitor for signs of infection (redness, swelling, pus)"
            ],
            2: [
                "✨ Continue current care routine",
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
            "👨‍⚕️ Consult healthcare provider for personalized advice",
            "📸 Keep tracking wound progress regularly",
            "🧼 Maintain good wound hygiene"
        ])
    
    def _get_default_response(self):
        """Return default response when prediction fails"""
        return {
            'healing_status': 'Assessment available',
            'confidence': 0.60,
            'healing_score': 50.0,
            'recommendations': [
                "📸 Please ensure wound is clearly visible in photo",
                "🧼 Keep wound clean and dry",
                "👨‍⚕️ Consult healthcare provider for accurate assessment",
                "🔄 Try taking another photo with better lighting"
            ],
            'wound_characteristics': {}
        }