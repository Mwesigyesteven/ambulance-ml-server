from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

app = Flask(__name__)
CORS(app)

MODEL_FILE = "routing_model.pkl"

MODEL_INFO = {
    "model_name": "No model trained yet",
    "accuracy": 0,
    "mae": 0,
    "training_date": None,
    "training_samples": 0,
    "is_active": False
}

ambulances = {
    "AMB-001": {
        "id": 1,
        "ambulance_number": "AMB-001",
        "current_lat": -1.977177,
        "current_lng": 30.099091,
        "status": "available",
        "last_update": None,
        "speed": 0,
        "satellites": 0
    }
}

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "success",
        "message": "Smart Ambulance ML and GPS Server is running"
    })

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "message": "ML and GPS server is online"
    })

@app.route("/update_position", methods=["POST"])
def update_position():
    try:
        data = request.get_json()

        if not data:
            return jsonify({
                "status": "error",
                "message": "No JSON data received"
            }), 400

        ambulance_id = data.get("ambulance_id", "AMB-001")
        lat = float(data.get("lat", 0))
        lng = float(data.get("lng", 0))
        speed = float(data.get("speed", 0))
        altitude = float(data.get("altitude", 0))
        satellites = int(data.get("satellites", 0))

        if lat == 0 or lng == 0:
            return jsonify({
                "status": "error",
                "message": "Invalid GPS coordinates"
            }), 400

        ambulances[ambulance_id] = {
            "id": 1,
            "ambulance_number": ambulance_id,
            "current_lat": lat,
            "current_lng": lng,
            "status": "available",
            "last_update": datetime.now().isoformat(),
            "speed": speed,
            "altitude": altitude,
            "satellites": satellites
        }

        return jsonify({
            "status": "success",
            "message": "Position updated",
            "ambulance": ambulances[ambulance_id]
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

@app.route("/get_ambulances", methods=["GET"])
def get_ambulances():
    return jsonify({
        "status": "success",
        "data": list(ambulances.values())
    })

@app.route("/train", methods=["POST"])
def train():
    try:
        if "file" not in request.files:
            return jsonify({
                "status": "error",
                "message": "No CSV file uploaded"
            }), 400

        file = request.files["file"]
        model_name = request.form.get("model_name", "routing_model")
        test_size = float(request.form.get("test_size", 0.2))

        df = pd.read_csv(file)

        required_cols = [
            "distance_km",
            "traffic_congestion",
            "time_of_day",
            "day_of_week",
            "actual_time_min"
        ]

        for col in required_cols:
            if col not in df.columns:
                return jsonify({
                    "status": "error",
                    "message": f"Missing required column: {col}"
                }), 400

        X = df[[
            "distance_km",
            "traffic_congestion",
            "time_of_day",
            "day_of_week"
        ]]

        y = df["actual_time_min"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=42
        )

        model = RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        with open(MODEL_FILE, "wb") as f:
            pickle.dump(model, f)

        global MODEL_INFO
        MODEL_INFO = {
            "model_name": model_name,
            "accuracy": round(float(r2), 4),
            "mae": round(float(mae), 2),
            "training_date": datetime.now().isoformat(),
            "training_samples": len(X_train),
            "is_active": True
        }

        return jsonify({
            "status": "success",
            "model_id": 1,
            "model_name": model_name,
            "metrics": {
                "mae": MODEL_INFO["mae"],
                "r2_score": MODEL_INFO["accuracy"]
            },
            "training_samples": MODEL_INFO["training_samples"],
            "test_samples": len(X_test)
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        features = data.get("features", [])

        if len(features) != 4:
            return jsonify({
                "status": "error",
                "message": "Expected 4 features"
            }), 400

        distance = float(features[0])
        traffic = float(features[1])

        if not os.path.exists(MODEL_FILE):
            eta = (distance / 30) * 60

            if traffic >= 3:
                eta *= 1.5
            elif traffic >= 2:
                eta *= 1.2

            return jsonify({
                "status": "success",
                "eta_minutes": round(eta, 1),
                "method": "fallback_estimation"
            })

        with open(MODEL_FILE, "rb") as f:
            model = pickle.load(f)

        X = np.array(features).reshape(1, -1)
        prediction = model.predict(X)[0]

        return jsonify({
            "status": "success",
            "eta_minutes": round(float(prediction), 1),
            "method": "ml_model"
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

@app.route("/get_active_model", methods=["GET"])
def get_active_model():
    return jsonify({
        "status": "success",
        "model": MODEL_INFO
    })

@app.route("/get_models", methods=["GET"])
def get_models():
    if MODEL_INFO["is_active"]:
        return jsonify({
            "status": "success",
            "models": [MODEL_INFO]
        })

    return jsonify({
        "status": "success",
        "models": []
    })

@app.route("/activate_model", methods=["POST"])
def activate_model():
    global MODEL_INFO

    MODEL_INFO["is_active"] = True

    return jsonify({
        "status": "success",
        "message": "Model activated"
    })

@app.route("/delete_model", methods=["POST"])
def delete_model():
    try:
        if os.path.exists(MODEL_FILE):
            os.remove(MODEL_FILE)

        global MODEL_INFO
        MODEL_INFO = {
            "model_name": "No model trained yet",
            "accuracy": 0,
            "mae": 0,
            "training_date": None,
            "training_samples": 0,
            "is_active": False
        }

        return jsonify({
            "status": "success",
            "message": "Model deleted"
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500
