import os
from flask import Flask, request, jsonify, render_template_string
from PIL import Image
from transformers import pipeline
import os

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Load an image classification model.
# Replace this with a validated deepfake detection model
# before using the application for real-world detection.
classifier = pipeline(
    "image-classification",
    model="umm-maybe/AI-image-detector"
)

@app.route("/")
def home():
    with open("index.html", "r", encoding="utf-8") as file:
        return render_template_string(file.read())


@app.route("/analyze", methods=["POST"])
def analyze():

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "Please select an image"}), 400

    try:
        image = Image.open(file.stream).convert("RGB")

        results = classifier(image)

        best = max(results, key=lambda item: item["score"])

        label = best["label"]
        score = round(best["score"] * 100, 2)

        return jsonify({
            "prediction": label,
            "confidence": score,
            "message": (
                "Model classification only. "
                "This is not proof of authenticity."
            )
        })

    except Exception as error:
        return jsonify({
            "error": "Unable to analyze this image. Please try another."
        }), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port, debug=False)
