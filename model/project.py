from roboflow import Roboflow
from inference import get_model
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Roboflow API Key
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")
if not ROBOFLOW_API_KEY:
    raise RuntimeError(
        "ROBOFLOW_API_KEY is not set. "
        "Copy .env.example to .env and provide your Roboflow API key."
    )


def initialize_roboflow():
    """
    Initialize the Roboflow instance using the API key.
    """
    return Roboflow(api_key=ROBOFLOW_API_KEY)


def player():
    """
    Load the player detection model using get_model.
    """
    PLAYER_MODEL_DETECTION_ID = "stride-rate/4"  # Update to your model version if needed
    PLAYER_DETECTION_MODEL = get_model(model_id=PLAYER_MODEL_DETECTION_ID, api_key=ROBOFLOW_API_KEY)
    print("Player model loaded successfully!")
    return PLAYER_DETECTION_MODEL


def field():
    """
    Load the field detection model using get_model.
    """
    FIELD_DETECTION_MODEL_ID = "football-field-detection-f07vi/15"  # Update to your model version if needed
    try:
        FIELD_DETECTION_MODEL = get_model(model_id=FIELD_DETECTION_MODEL_ID, api_key=ROBOFLOW_API_KEY)
        print("Field model loaded successfully!")
        return FIELD_DETECTION_MODEL
    except Exception as e:
        print(f"Error loading field model: {e}")
        return None

