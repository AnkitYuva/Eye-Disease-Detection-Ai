from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
import csv
import io
from starlette.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional

import model
from risk_logic import calculate_risk
import database
import ai_suggestions

app = FastAPI()

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*", "null"], # "null" for local file:// access
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.get("/")
def read_root():
    return {"message": "Eye Disease Detection AI platform is running"}

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_file": os.path.basename(model.MODEL_PATH),
        "enhanced_features": ["Grad-CAM", "TTA", "Confidence Sharpening"]
    }

@app.post("/analyze-eye")
async def analyze_eye(file: UploadFile = File(...)):
    file_path = f"{UPLOAD_DIR}/{file.filename}"
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        print(f"DEBUG: Processing request for {file.filename}")
        predictions = model.predict(file_path)
        
        # Safety Check: If model returned an error, return it directly
        if "error" in predictions:
            print(f"DEBUG: Model prediction error: {predictions['error']}")
            return predictions
            
        risk_data = calculate_risk(predictions, mode="eye")
        result = {
            "predictions": predictions,
            "vision_risk_level": risk_data["risk_level"],
            "status": risk_data["status"]
        }
        database.save_analysis("eye", {"filename": file.filename}, result)
        return result
    except Exception as e:
        print(f"DEBUG: Critical error in analyze_eye: {str(e)}")
        import traceback
        traceback.print_exc()
        return {"error": f"Server crash during analysis: {str(e)}"}

@app.get("/history")
def get_history():
    return database.get_history()

@app.get("/export-history")
def export_history():
    history = database.get_history(limit=1000)
    
    stream = io.StringIO()
    writer = csv.writer(stream)
    
    # Write header
    writer.writerow(["Timestamp", "Mode", "Status/Result", "Risk Level", "Input Data"])
    
    for item in history:
        # Parse result
        res = item.get("result", {})
        status = res.get("status", "N/A")
        if isinstance(status, dict): status = str(status) # Handle legacy
        
        risk = res.get("risk_level", res.get("vision_risk_level", "N/A"))
        
        # Parse input
        inp = str(item.get("input_data", ""))
        
        writer.writerow([item.get("timestamp"), item.get("mode"), status, risk, inp])
        
    response = StreamingResponse(iter([stream.getvalue()]), media_type="text/csv")
    response.headers["Content-Disposition"] = "attachment; filename=history.csv"
    return response

class SuggestionRequest(BaseModel):
    mode: str
    status: str
    risk_level: str
    predictions: Optional[dict] = None
    metrics: Optional[dict] = None

@app.post("/get-ai-suggestions")
async def get_ai_suggestions(request: SuggestionRequest):
    """Generate AI-powered health suggestions based on diagnostic results"""
    try:
        suggestion = ai_suggestions.generate_health_suggestion(
            mode=request.mode,
            status=request.status,
            risk_level=request.risk_level,
            predictions=request.predictions,
            metrics=request.metrics
        )
        return {"suggestion": suggestion}
    except Exception as e:
        return {"error": str(e), "suggestion": ai_suggestions.get_fallback_suggestion(request.mode, request.status, request.risk_level)}
