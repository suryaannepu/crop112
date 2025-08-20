from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib
import requests
import os
import re
from flask_cors import CORS
from datetime import datetime
from flask_socketio import SocketIO, emit

app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

# Store the latest sensor data
latest_sensor_data = {}
last_sensor_update = None
sensor_data_history = []

# Load ML model if available
try:
    model = joblib.load("model.pkl")
    model_available = True
    print("ML model loaded successfully")
except Exception as e:
    model_available = False
    print(f"ML model not found. Using AI fallback. Error: {str(e)}")

# AI API Config
AI_API_KEY = os.environ.get("AI_API_KEY", "AIzaSyCuRpj7gFtp05T2npjSj54hGcoBVC9PAAM")
AI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={AI_API_KEY}"

# Plant stage moisture requirement
PLANT_STAGE_MOISTURE = {
    "seedling": {"min": 60, "max": 80},
    "vegetative": {"min": 70, "max": 85},
    "flowering": {"min": 75, "max": 90},
    "fruiting": {"min": 80, "max": 95},
    "mature": {"min": 70, "max": 85}
}

# Soil type water retention factors
SOIL_WATER_RETENTION = {
    "sandy": 0.6,    # Low water retention
    "loamy": 1.0,    # Medium water retention (baseline)
    "clay": 1.4,     # High water retention
    "silt": 1.2      # Medium-high water retention
}

# Call AI API
def call_ai(prompt_text):
    headers = {"Content-Type": "application/json"}
    payload = {
        "contents": [{"parts": [{"text": prompt_text}]}],
        "generationConfig": {
            "maxOutputTokens": 800, 
            "temperature": 0.3,
            "topP": 0.8
        }
    }
    try:
        response = requests.post(AI_URL, json=payload, headers=headers, timeout=30)
        if response.status_code == 200:
            result = response.json()
            return result["candidates"][0]["content"]["parts"][0]["text"]
        return f"Error {response.status_code}: {response.text}"
    except Exception as e:
        return f"Error calling AI API: {str(e)}"

# Calculate base water requirement based on plant stage and conditions
def calculate_base_water_requirement(plant_stage, soil_type, temperature, humidity, water_deficit):
    # Base water requirements by plant stage (mL)
    base_requirements = {
        "seedling": 100,
        "vegetative": 250,
        "flowering": 400,
        "fruiting": 500,
        "mature": 300
    }
    
    base_ml = base_requirements.get(plant_stage.lower(), 200)
    
    # Adjust for soil type
    soil_factor = SOIL_WATER_RETENTION.get(soil_type.lower(), 1.0)
    base_ml *= soil_factor
    
    # Adjust for temperature (higher temp = more water)
    temp_factor = 1 + ((temperature - 25) / 50)  # 25°C is baseline
    base_ml *= max(0.7, min(temp_factor, 1.5))  # Limit between 70% and 150%
    
    # Adjust for humidity (higher humidity = less water)
    hum_factor = 1 - ((humidity - 50) / 150)  # 50% is baseline
    base_ml *= max(0.7, min(hum_factor, 1.3))  # Limit between 70% and 130%
    
    # Adjust for water deficit
    if water_deficit > 0:
        base_ml += water_deficit * 80  # Add extra water for deficit
    
    return max(0, min(round(base_ml), 1000))  # Ensure reasonable limits

# Extract water amount (mL) with improved parsing
def extract_water_amount(response_text, water_deficit, plant_stage, soil_type, temperature, humidity):
    # First try to find exact match in the response
    matches = re.findall(r"(\d+)\s*(ml|milliliters|mL|ML)", response_text, re.IGNORECASE)
    if matches:
        for match in matches:
            amount = int(match[0])
            if 10 <= amount <= 1000:  # Reasonable range check
                return amount
    
    # If no valid amount found in response, use calculated base requirement
    return calculate_base_water_requirement(plant_stage, soil_type, temperature, humidity, water_deficit)

# Format AI response with better parsing
def format_ai_response(response):
    # Clean up the response
    response = re.sub(r"\*\*|\*|__|_", "", response)
    response = re.sub(r"^\d+[\.\)\-\:]\s*", "", response, flags=re.MULTILINE)
    
    # Split into lines and clean
    lines = [line.strip() for line in response.split("\n") if line.strip()]
    
    # Look for specific sections
    sections = {
        "Water Amount": "",
        "Irrigation Timing": "",
        "Soil Management": "",
        "Precautions": "",
        "Additional Recommendations": ""
    }
    
    current_section = None
    for line in lines:
        # Check if this line starts a new section
        for section in sections:
            if line.lower().startswith(section.lower()):
                current_section = section
                line = line[len(section):].lstrip(": ").strip()
                if line:
                    sections[current_section] = line
                break
        else:
            # If we're in a section, add to it
            if current_section and line:
                if sections[current_section]:
                    sections[current_section] += " " + line
                else:
                    sections[current_section] = line
    
    # Create ordered suggestions
    ordered_suggestions = []
    for section, content in sections.items():
        if content:
            ordered_suggestions.append(f"{section}: {content}")
    
    # If we didn't find structured content, use the original lines
    if not ordered_suggestions:
        ordered_suggestions = [line for line in lines if len(line) > 10]
    
    return ordered_suggestions

# Analyze moisture
def analyze_moisture_level(moisture_level, plant_stage, rain_forecast, temperature, humidity):
    if plant_stage.lower() not in PLANT_STAGE_MOISTURE:
        return "Unknown plant stage", 0

    req = PLANT_STAGE_MOISTURE[plant_stage.lower()]
    min_req, max_req = req["min"], req["max"]

    rain_adj = 0.8 if str(rain_forecast).lower() in ["yes", "true", "1"] else 1
    temp_adj = 1.2 if temperature > 30 else 0.8 if temperature < 15 else 1
    hum_adj = 0.8 if humidity > 70 else 1.2 if humidity < 30 else 1

    total_adj = rain_adj * temp_adj * hum_adj
    min_adj, max_adj = min_req * total_adj, max_req * total_adj

    if moisture_level < min_adj:
        return f"Low soil moisture for {plant_stage} stage. Immediate irrigation recommended.", min_adj - moisture_level
    elif moisture_level > max_adj:
        return f"High soil moisture for {plant_stage} stage. Irrigation not needed. Consider drainage.", -(moisture_level - max_adj)
    else:
        return f"Optimal soil moisture for {plant_stage} stage. Maintenance irrigation only.", 0

@app.route("/")
def home():
    return render_template("index.html", sensor_data=latest_sensor_data)

@app.route("/predict-water", methods=["POST"])
def predict_water():
    data = request.json
    crop_name = data.get("crop_name", "")
    soil_type = data.get("soil_type", "")
    plant_stage = data.get("plant_stage", "")
    other_conditions = data.get("other_conditions", "Normal")

    try:
        moisture_level = float(data.get("moisture_level", 50))
    except:
        moisture_level = 50

    rain_forecast = data.get("rain_forecast", "No") or "No"
    temperature = float(data.get("temperature", 25) or 25)
    humidity = float(data.get("humidity", 50) or 50)

    if not crop_name or not soil_type or not plant_stage:
        return jsonify({"error": "Missing required fields"}), 400

    moisture_analysis, water_deficit = analyze_moisture_level(
        moisture_level, plant_stage, rain_forecast, temperature, humidity
    )

    # Improved prompt with clearer structure and examples
    prompt = f"""
    As an agricultural irrigation expert, provide precise irrigation recommendations for a single {crop_name} plant.

    CONTEXT:
    - Crop: {crop_name}
    - Soil Type: {soil_type}
    - Plant Stage: {plant_stage}
    - Current Soil Moisture: {moisture_level}%
    - Temperature: {temperature}°C
    - Humidity: {humidity}%
    - Rain Expected: {rain_forecast}
    - Additional Conditions: {other_conditions}
    - Water Deficit/Surplus: {water_deficit:.1f}%

    Please structure your response EXACTLY as follows with these section headers:

    Water Amount: [Provide exact amount in mL, considering all factors. Example: "250 mL"]
    Irrigation Timing: [Best time for irrigation based on current conditions]
    Application Method: [Recommended irrigation technique]
    Soil Management: [Suggestions for soil care related to irrigation]
    Precautions: [Important warnings or considerations]
    Additional Recommendations: [Other relevant advice]

    IMPORTANT FORMATTING RULES:
    1. Use only the section headers exactly as shown above
    2. Do not use numbering, bullets, or markdown formatting
    3. Keep each section concise (1-2 sentences)
    4. Provide specific, actionable advice
    5. Base recommendations on scientific agricultural principles

    Calculate the water amount considering:
    - {soil_type} soil's water retention characteristics
    - {plant_stage} stage water requirements
    - Current environmental conditions (temp: {temperature}°C, humidity: {humidity}%)
    - Rain forecast: {rain_forecast}
    - Moisture deficit/surplus: {water_deficit:.1f}%
    """
    
    ai_answer = call_ai(prompt)
    water_amount_ml = extract_water_amount(ai_answer, water_deficit, plant_stage, soil_type, temperature, humidity)
    suggestions = format_ai_response(ai_answer)

    return jsonify({
        "source": "AI Analysis",
        "predicted_water_ml": water_amount_ml,
        "suggestions": suggestions,
        "water_deficit": round(water_deficit, 2),
        "moisture_analysis": moisture_analysis,
        "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })

@app.route("/sensor-data", methods=["POST"])
def receive_sensor_data():
    global latest_sensor_data, last_sensor_update, sensor_data_history
    
    data = request.json
    if not data:
        return jsonify({"error": "No data provided"}), 400
    
    # Update latest sensor data
    latest_sensor_data = {**data, "timestamp": datetime.now().isoformat()}
    last_sensor_update = datetime.now()
    
    # Add to history (keep last 100 readings)
    sensor_data_history.append(latest_sensor_data)
    if len(sensor_data_history) > 100:
        sensor_data_history = sensor_data_history[-100:]
    
    # Notify all connected clients via SocketIO
    socketio.emit('sensor_update', {
        'data': latest_sensor_data,
        'timestamp': last_sensor_update.strftime("%Y-%m-%d %H:%M:%S")
    })
    
    return jsonify({
        "status": "success",
        "received_data": latest_sensor_data,
        "timestamp": last_sensor_update.strftime("%Y-%m-%d %H:%M:%S")
    })

@app.route("/latest-sensor-data", methods=["GET"])
def get_latest_sensor_data():
    ts = last_sensor_update.strftime("%Y-%m-%d %H:%M:%S") if last_sensor_update else None
    return jsonify({"sensor_data": latest_sensor_data, "last_update": ts})

@app.route("/sensor-history", methods=["GET"])
def get_sensor_history():
    return jsonify({"history": sensor_data_history})

@app.route("/health")
def health_check():
    return jsonify({"status": "healthy"})

@socketio.on('connect')
def handle_connect():
    print('Client connected')
    if latest_sensor_data:
        emit('sensor_update', {
            'data': latest_sensor_data,
            'timestamp': last_sensor_update.strftime("%Y-%m-%d %H:%M:%S") if last_sensor_update else None
        })

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    socketio.run(app, host="0.0.0.0", port=port, debug=False)