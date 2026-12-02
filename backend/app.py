"""
app.py
------

Optional Flask wrapper sharing the exact same api_service engine as server.py,
plus static frontend serving.
"""

from __future__ import annotations

import os
import sys

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

FRONTEND_DIR = os.path.abspath(os.path.join(BACKEND_DIR, "..", "frontend"))

import api_service  # noqa: E402

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
CORS(app)


@app.route("/")
def serve_index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/api/health", methods=["GET"])
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "version": "2.0"})


@app.route("/api/datasets", methods=["GET"])
@app.route("/datasets", methods=["GET"])
def get_datasets():
    status, payload = api_service.handle_datasets()
    return jsonify(payload), status


@app.route("/api/states", methods=["GET"])
@app.route("/states", methods=["GET"])
def get_states():
    status, payload = api_service.handle_states(request.args.to_dict())
    return jsonify(payload), status


@app.route("/api/matrix", methods=["GET"])
@app.route("/matrix", methods=["GET"])
def get_matrix():
    status, payload = api_service.handle_matrix(request.args.to_dict())
    return jsonify(payload), status


@app.route("/api/dashboard", methods=["GET"])
@app.route("/dashboard", methods=["GET"])
def get_dashboard():
    status, payload = api_service.handle_dashboard(request.args.to_dict())
    return jsonify(payload), status


@app.route("/api/predict", methods=["POST"])
@app.route("/predict", methods=["POST"])
def predict():
    body = request.get_json(force=True, silent=True) or {}
    status, payload = api_service.handle_predict(body)
    return jsonify(payload), status


@app.route("/api/recommend", methods=["POST"])
@app.route("/recommend", methods=["POST"])
def recommend():
    body = request.get_json(force=True, silent=True) or {}
    status, payload = api_service.handle_recommend(body)
    return jsonify(payload), status


@app.route("/api/montecarlo", methods=["POST"])
@app.route("/montecarlo", methods=["POST"])
def montecarlo():
    body = request.get_json(force=True, silent=True) or {}
    status, payload = api_service.handle_montecarlo(body)
    return jsonify(payload), status


@app.route("/api/backtest", methods=["POST"])
@app.route("/backtest", methods=["POST"])
def backtest():
    body = request.get_json(force=True, silent=True) or {}
    status, payload = api_service.handle_backtest(body)
    return jsonify(payload), status


@app.route("/api/upload", methods=["POST"])
@app.route("/upload", methods=["POST"])
def upload():
    body = request.get_json(force=True, silent=True) or {}
    status, payload = api_service.handle_upload(body)
    return jsonify(payload), status


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
