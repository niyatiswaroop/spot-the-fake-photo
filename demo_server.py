"""
Tiny live demo: browser webcam -> POST frame -> predict.py score -> live gauge.

Usage:
    python demo_server.py
Then open http://localhost:5000 in a browser and allow camera access.

This is the bonus "impressive" deliverable from the brief -- everything
else in the app (feature extraction, model) is unchanged; this just wraps
predict_array() from predict.py behind a one-route local Flask server so a
browser can call it live instead of running the CLI on a saved file.

Known limitation: browsers only grant camera access (getUserMedia) on
localhost or HTTPS. Opening http://localhost:5050 on the same machine
works; opening the LAN address Flask prints (e.g. http://192.168.x.x:5050)
from a phone on the same network will NOT get camera access without a
TLS cert, which felt like overkill for a "tiny demo."
"""

import cv2
import numpy as np
from flask import Flask, request, jsonify, send_from_directory

from predict import predict_array

app = Flask(__name__)


@app.route("/")
def index():
    return send_from_directory(".", "demo.html")


@app.route("/predict", methods=["POST"])
def predict_endpoint():
    file_bytes = np.frombuffer(request.data, dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "could not decode image"}), 400
    score = predict_array(img)
    return jsonify({"score": score})


if __name__ == "__main__":
    port = 5050  # 5000 collides with macOS AirPlay Receiver on many Macs
    print(f"Open http://localhost:{port} in your browser (camera permission required).")
    app.run(host="0.0.0.0", port=port, debug=False)
