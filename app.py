# ── app.py ──────────────────────────────────────────────────────────────────
import os
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from utils.predictor import WastePredictor

UPLOAD_FOLDER = Path("static/uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "webp"}

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
predictor = WastePredictor()


def _allowed(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/how-it-works")
def how_it_works():
    return render_template("how_it_works.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file field in request"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    if not _allowed(file.filename):
        return jsonify({"error": "File type not allowed"}), 400

    ext = Path(secure_filename(file.filename)).suffix
    filename = f"{uuid.uuid4().hex}{ext}"
    save_path = UPLOAD_FOLDER / filename
    file.save(save_path)

    result = predictor.predict(str(save_path))
    result["image_url"] = f"/static/uploads/{filename}"
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True)
