from flask import Flask, request, jsonify, send_from_directory
import os
import cv2
import numpy as np
from ultralytics import YOLO
from modelruncode import (
    read_environmental_data,
    analyze_causes,
    generate_recommendations,
    create_visual_report,
    extract_leaf_features
)

# Setup
app = Flask(__name__)
IMAGE_DIR = "static"
os.makedirs(IMAGE_DIR, exist_ok=True)

# Load model at startup
MODEL_PATH = "best.pt"  # Ensure this file exists in project root
model = YOLO(MODEL_PATH)

# Get correct port if running on Render
PORT = int(os.environ.get("PORT", 5000))

@app.route("/predict", methods=["POST"])
def predict():
    # Check if file sent
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400
    
    file = request.files["image"]
    file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    # Save uploaded file
    uploaded_path = os.path.join(IMAGE_DIR, "uploaded.jpg")
    cv2.imwrite(uploaded_path, image_bgr)

    # Run YOLO prediction
    results = model(image_bgr, conf=0.25)[0]
    predicted_path = os.path.join(IMAGE_DIR, "predicted_output.jpg")
    results.save(filename=predicted_path)

    # Extract leaf features and analyze
    leaf_features = extract_leaf_features(results)
    env_data = read_environmental_data("environmental_data.json")
    causes = analyze_causes(leaf_features, env_data)
    recommendations = generate_recommendations(causes, env_data)

    # Create vineyard report image
    report_path = os.path.join(IMAGE_DIR, "vineyard_report.jpg")
    create_visual_report(leaf_features, env_data, causes, recommendations, output_file=report_path)

    # Build URLs
    base_url = request.host_url.rstrip("/")
    return jsonify({
        "uploaded_image_url": f"{base_url}/static/uploaded.jpg",
        "predicted_image_url": f"{base_url}/static/predicted_output.jpg",
        "report_image_url": f"{base_url}/static/vineyard_report.jpg",
        "causes": causes,
        "recommendations": recommendations
    })

# Serve static files
@app.route("/static/<path:filename>")
def serve_static_files(filename):
    return send_from_directory(IMAGE_DIR, filename)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT)
