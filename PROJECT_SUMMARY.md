# Eye Detection System - Project Summary

## 1. Project Overview
This project is an **AI-powered Multi-Disease Detection System** capable of analyzing various medical images and data to detect diseases including Eye Diseases (Retinopathy, Glaucoma, etc.), Brain Tumors, Diabetes, Heart Disease, and Skin Cancer. It uses a **FastAPI** backend to serve AI models and a **HTML/JS** frontend for user interaction.

---

## 2. Code Statistics
| Component | File | Lines of Code | Total |
| :--- | :--- | :--- | :--- |
| **Backend** | `main.py` | 199 | **642** |
| | `model.py` | 247 | |
| | `ai_suggestions.py` | 94 | |
| | `database.py` | 41 | |
| | `risk_logic.py` | 29 | |
| | `preprocess.py` | 21 | |
| | `run_server.py` | 11 | |
| **Frontend** | `style.css` | 495 | **1,004** |
| | `script.js` | 327 | |
| | `index.html` | 182 | |
| **TOTAL** | | | **1,646** |

---

## 3. Project Structure
The project follows a standard client-server architecture:

```
EyeDetectionSystem/
├── backend/                  # Server-side logic (Python)
│   ├── main.py               # Main API application (FastAPI)
│   ├── model.py              # Model loading & prediction logic
│   ├── risk_logic.py         # Risk assessment rules
│   ├── ai_suggestions.py     # GenAI integration (Gemini)
│   ├── database.py           # Database operations
│   └── requirements.txt      # Dependencies
│
├── frontend/                 # Client-side interface
│   ├── index.html            # Main User Interface
│   ├── script.js             # Logic for uploads & API calls
│   └── style.css             # Styling & Animations
│
├── Model/                    # Saved AI Models
│   ├── trained_eye_disease_model.pkl
│   ├── heart_model.pkl
│   └── diabetes_model.pkl
│
├── Brain Model/              # Brain Tumor Model
│   └── my_model.keras
│
└── uploads/                  # Temporary storage for uploaded images
```

---

## 4. Technologies & Languages Used
*   **Backend Language**: Python 3.9+
*   **Frontend Languages**: HTML5, CSS3, JavaScript (ES6+)
*   **Frameworks**:
    *   **FastAPI**: High-performance web framework for building APIs.
    *   **FastAI / PyTorch**: For Eye Disease model (ResNet50).
    *   **TensorFlow / Keras**: For Brain Tumor model.
    *   **Scikit-Learn**: For Heart and Diabetes models.
    *   **Google Gemini API**: For generating health suggestions.

---

## 5. Models Used
| Disease Type | Model Architecture | Input Type | Output |
| :--- | :--- | :--- | :--- |
| **Eye Disease** | **ResNet50** (Transfer Learning) | Retinal Fundus Image | Probabilities for 4 classes (Cataract, DR, Glaucoma, Normal) |
| **Brain Tumor** | **CNN** (Custom Keras Model) | MRI Scan Image | Glioma, Meningioma, Pituitary, or No Tumor |
| **Diabetes** | **Random Forest / Logistic Reg** | Clinical Data (8 metrics) | Diabetic / Normal |
| **Heart** | **Logistic Regression** | Clinical Data (13 metrics) | Diseased / Normal |
| **Skin** | **ViT (Vision Transformer)** | Skin Lesion Image | Benign / Malignant |

---

## 6. How It Works (Data Flow)
1.  **User Action**: User uploads an image or enters data on the Frontend.
2.  **Frontend Logic**: `script.js` sends the data via a `POST` request to the Backend.
3.  **Backend Processing**: `main.py` receives the request and saves the image (if applicable).
4.  **AI Prediction**: `model.py` loads the appropriate model and runs inference.
5.  **Risk & Suggestions**: `risk_logic.py` calculates risk level, and `ai_suggestions.py` fetches health advice from Gemini.
6.  **Response**: Backend returns a JSON response with predictions, risk level, and suggestions.
7.  **Display**: Frontend parses the JSON and updates the UI.

---

## 7. Key Functions Used

### Backend (`backend/model.py`)
**`predict(image_path)`**: Predicts eye diseases.
```python
def predict(image_path):
    # Load image and run through FastAI learner
    pred_class, pred_idx, probs = eye_learner.predict(image_path)
    vocab = list(eye_learner.dls.vocab)
    # Return dictionary of disease probabilities
    return {class_name: float(probs[i]) for i, class_name in enumerate(vocab)}
```

**`predict_brain(image_path)`**: Predicts brain tumors.
```python
def predict_brain(image_path):
    # Preprocess image for TensorFlow model
    img = tf.keras.utils.load_img(image_path, target_size=(224, 224))
    img_array = tf.keras.utils.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    predictions = brain_model.predict(img_array)
    # Map output to likelihoods
    return {category: float(predictions[0][i]) for i, category in enumerate(BRAIN_CATEGORIES)}
```

### Backend (`backend/main.py`)
**`analyze_eye` (API Endpoint)**: Handles eye analysis requests.
```python
@app.post("/analyze-eye")
async def analyze_eye(file: UploadFile = File(...)):
    # Save file locally
    file_path = f"{UPLOAD_DIR}/{file.filename}"
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Get Prediction & Risk
    predictions = model.predict(file_path)
    risk_data = calculate_risk(predictions)
    
    return {
        "predictions": predictions,
        "vision_risk_level": risk_data["risk_level"],
        "status": risk_data["status"]
    }
```

### Frontend (`frontend/script.js`)
**`uploadImage()`**: Sends data to backend.
```javascript
async function uploadImage() {
    // Determine endpoint based on currentMode
    // ...
    if (currentMode === 'diabetes') {
        endpoint = "http://127.0.0.1:8001/analyze-diabetes";
        // ... (FormData collection)
    } else {
        const file = imageInput.files[0];
        endpoint = "http://127.0.0.1:8001/analyze-eye"; // or other mode
        const formData = new FormData();
        formData.append("file", file);
        body = formData;
    }

    // Send Request
    const response = await fetch(endpoint, { method: "POST", body: body });
    const data = await response.json();

    // Show Results
    displayResults(data);
}
```

---

## 8. Output Structure
The backend returns data in **JSON** format.

**Example Response (Eye Analysis):**
```json
{
    "predictions": {
        "diabetic_retinopathy": 0.85,
        "glaucoma": 0.05,
        "cataract": 0.02,
        "normal": 0.08
    },
    "vision_risk_level": "HIGH",
    "status": "Diabetic Retinopathy"
}
```

---

## 9. How to Run

1.  **Start the Backend Server**:
    Open a terminal in the project folder and run:
    ```bash
    python start_backend.py
    ```
    *or*
    ```bash
    uvicorn backend.main:app --reload --port 8001
    ```

2.  **Start the Frontend**:
    Simply open the `frontend/index.html` file in your web browser (Chrome/Edge).

3.  **Usage**:
    *   Select a mode (Eye, Brain, Diabetes, etc.) from the sidebar.
    *   Upload an image or enter data.
    *   Click "Analyze".
    *   View results and AI-generated health suggestions.
