import joblib
import os
import random
import logging

logger = logging.getLogger(__name__)

# Assumed path for the trained model
MODEL_PATH = "storm_model.pkl"

def load_model():
    """Attempt to load the pre-trained joblib model."""
    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception as e:
            logger.error(f"Error loading model from {MODEL_PATH}: {e}")
            return None
    return None

def predict_kp_index(solar_wind_speed: float, bz_magnetfield: float, current_kp: float) -> float:
    """
    Predicts the Kp index in 3 hours based on current conditions.
    Uses the loaded joblib model if available, otherwise returns a mock prediction.
    """
    model = load_model()
    
    if model:
        try:
            # Assumes model expects a list/array with features in this order
            prediction = model.predict([[solar_wind_speed, bz_magnetfield, current_kp]])
            return float(prediction[0])
        except Exception as e:
            logger.error(f"Model prediction failed: {e}. Falling back to mock prediction.")
            
    # --- MOCK PREDICTION LOGIC ---
    logger.info("Using mock prediction model...")
    # Base logic: If Bz is negative and speed is high, Kp tends to go up
    base_prediction = current_kp if current_kp is not None else 2.0
    
    if solar_wind_speed and solar_wind_speed > 500:
        base_prediction += 1.5
    if bz_magnetfield and bz_magnetfield < -5.0:
        base_prediction += 2.0
        
    # Introduce random variance (-1.0 to 1.0)
    mock_prediction = base_prediction + random.uniform(-1.0, 1.0)
    
    # Ensure realistic Kp bounds (0.0 to 9.0)
    final_kp = max(0.0, min(9.0, round(mock_prediction, 2)))
    return final_kp
