import os
from dotenv import load_dotenv
from roboflow import Roboflow

# Load environment variables
load_dotenv()

# Roboflow API Key
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")
if not ROBOFLOW_API_KEY:
    raise RuntimeError(
        "ROBOFLOW_API_KEY is not set. "
        "Copy .env.example to .env and provide your Roboflow API key."
    )

rf = Roboflow(api_key=ROBOFLOW_API_KEY)
project = rf.workspace("idunno").project("stride-rate")

# Get the model you want (replace 'model_version' with the correct version number)
model = project.version(5).model  # You can adjust the version number as per your project

# Export the model in ONNX format
model.download("onnx")  # Downloads the ONNX weights for the model

print("ONNX weights downloaded successfully!")
