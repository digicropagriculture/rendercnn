from flask import Flask, request, jsonify, send_from_directory
import cv2
import numpy as np
import os
from ultralytics import YOLO
from modelruncode import (
    read_environmental_data,
    analyze_causes,
    generate_recommendations,
    create_visual_report,
    extract_leaf_features
)

app = Flask(__name__)

# Load YOLO model once at startup
model = YOLO("best.pt")

# Image directory for uploads and outputs
IMAGE_DIR = "static"
os.makedirs(IMAGE_DIR, exist_ok=True)

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]
    file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    # Save uploaded image
    uploaded_path = os.path.join(IMAGE_DIR, "uploaded.jpg")
    cv2.imwrite(uploaded_path, image_bgr)

    # Run YOLO prediction
    result = model(image_bgr)[0]

    predicted_path = os.path.join(IMAGE_DIR, "predicted_output.jpg")
    result.save(filename=predicted_path)

    # Extract leaf features from prediction results
    leaf_features = extract_leaf_features(image_bgr, result, model.names)

    # Read environmental data
    env_data = read_environmental_data("environmental_data.json")

    # Analyze causes and generate recommendations
    causes = analyze_causes(leaf_features, env_data)
    recommendations = generate_recommendations(causes, env_data)

    # Create visual report image
    report_path = os.path.join(IMAGE_DIR, "vineyard_report.jpg")
    create_visual_report(leaf_features, env_data, causes, recommendations, report_path)

    # Return URLs of images for frontend consumption
    base_url = request.host_url.rstrip("/")
    return jsonify({
        "uploaded_image_url": f"{base_url}/static/uploaded.jpg",
        "predicted_image_url": f"{base_url}/static/predicted_output.jpg",
        "report_image_url": f"{base_url}/static/vineyard_report.jpg",
        "causes": causes,
        "recommendations": recommendations
    })

# Proper route to serve static files
@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory(IMAGE_DIR, filename)

if __name__ == "__main__":
    # Use the port Render assigns via environment variable PORT, default 5000 locally
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
