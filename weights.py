from roboflow import Roboflow
rf = Roboflow(api_key="VD3tzeYndEf8uMvnrePD")
project = rf.workspace("idunno").project("stride-rate")
                

# Get the model you want (replace 'model_version' with the correct version number)
model = project.version(5).model  # You can adjust the version number as per your project

# Export the model in ONNX format
model.download("onnx")  # Downloads the ONNX weights for the model

print("ONNX weights downloaded successfully!")
