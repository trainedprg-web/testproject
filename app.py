import os
import joblib
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from typing import List

# Import our training script in case we need to auto-train
from model_train import train_model

# Initialize the FastAPI app
app = FastAPI(title="Iris Classifier API")

# Enable CORS for all origins (required for web app integration)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the model on startup
MODEL_PATH = 'model.pkl'
model_data = None

@app.on_event("startup")
def load_model():
    global model_data
    # If the model file doesn't exist, train it automatically
    if not os.path.exists(MODEL_PATH):
        print("Model not found. Running training script...")
        train_model()
    
    # Load the model from disk
    print(f"Loading model from {MODEL_PATH}...")
    model_data = joblib.load(MODEL_PATH)
    print("Model loaded successfully.")

# Define the input schema for the prediction endpoint
class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.post("/api/predict")
async def predict(features: IrisFeatures):
    if model_data is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        # Prepare the input data for the model
        input_data = [[
            features.sepal_length,
            features.sepal_width,
            features.petal_length,
            features.petal_width
        ]]
        
        # Get the prediction from the model
        model = model_data['model']
        target_names = model_data['target_names']
        
        prediction_idx = model.predict(input_data)[0]
        prediction_label = target_names[int(prediction_idx)]
        
        # Get prediction probability (confidence)
        probabilities = model.predict_proba(input_data)[0]
        confidence = float(max(probabilities))
        
        return {
            "prediction": prediction_label,
            "confidence": confidence,
            "all_probabilities": dict(zip(target_names, probabilities.tolist()))
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/api/health")
def health_check():
    return {"status": "healthy", "model_loaded": model_data is not None}

# Serve static files from the 'dist' directory after the build is complete
dist_path = os.path.join(os.getcwd(), "dist")

if os.path.exists(dist_path):
    app.mount("/assets", StaticFiles(directory=os.path.join(dist_path, "assets")), name="assets")

@app.get("/{full_path:path}")
async def serve_spa(full_path: str):
    # If it's an API route, let FastAPI handle it (shouldn't really happen with prefixing but good for safety)
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API route not found")
    
    # Check if the requested path is a file in dist
    file_path = os.path.join(dist_path, full_path)
    if os.path.isfile(file_path):
        return FileResponse(file_path)
    
    # Fallback to index.html for SPA routing
    index_path = os.path.join(dist_path, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    
    return {"message": "Welcome to the Iris API. Frontend not built yet."}

# Entry point for running the application
if __name__ == "__main__":
    port = int(os.getenv("PORT", 3000))
    uvicorn.run(app, host="0.0.0.0", port=port)
