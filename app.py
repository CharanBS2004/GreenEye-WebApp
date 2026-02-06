import os
import uuid
import requests
from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO

app = Flask(__name__)

# --- CONFIGURATION ---
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# API CONFIG
API_URL = os.getenv("LANGFLOW_API")
AUTH_TOKEN = os.getenv("LANGFLOW_TOKEN")
ORG_ID = os.getenv("LANGFLOW_ORGID")



# Load Model Once (More efficient than loading it per request)
# Ensure best.pt is in the same folder as app.py
try:
    model = YOLO('best.pt').to("cpu")
except:
    print("Warning: 'best.pt' not found. Please upload your model file.")
    model = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    # Save file temporarily
    filename = str(uuid.uuid4()) + ".jpg"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    try:
        # 1. Run YOLO
        if not model:
            return jsonify({'error': 'Model not loaded'}), 500
            
        results = model(filepath)
        
        # Extract best result
        top_result = results[0].probs
        class_id = top_result.top1
        confidence = float(top_result.top1conf)
        prediction_name = results[0].names[class_id]

        # 2. Call Langflow API
        treatment_text = get_treatment_details(prediction_name, confidence)

        return jsonify({
            'diagnosis': prediction_name,
            'confidence': f"{confidence * 100:.2f}",
            'treatment': treatment_text
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        # Clean up uploaded file
        if os.path.exists(filepath):
            os.remove(filepath)

def get_treatment_details(disease_name, confidence):
    input_prompt = f"Based on the provided data, give me the symptoms and treatment for {disease_name} in Cotton plants."
    
    payload = {
        "input_type": "chat",
        "input_value": input_prompt,
        "output_type": "chat",
        "session_id": str(uuid.uuid4())
    }

    headers = {
        "X-DataStax-Current-Org":ORG_ID,
        "Authorization": AUTH_TOKEN,
        "Content-Type": "application/json",
        "Accept":"application/json"
    }

    try:
        response = requests.request("POST", API_URL, json=payload, headers=headers)
        response.raise_for_status()
        result = response.json()
        
        # Navigate the JSON response safely
        raw_text = result.get('outputs', [{}])[0].get('outputs', [{}])[0].get('results', {}).get('message', {}).get('text')
        return raw_text if raw_text else "No treatment info returned."
    except Exception as e:
        return f"API Error: {e}"

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
