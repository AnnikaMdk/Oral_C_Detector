"""
Web front end for the oral image classifier.

    set HOST=0.0.0.0 to reach it from a phone on the same Wi-Fi

    python app.py            then open http://127.0.0.1:5000

Upload any image; the trained model says whether it is an oral image.
"""

import base64
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

from predictor import OralGatekeeper

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
app.config["TEMPLATES_AUTO_RELOAD"] = True

print("loading model (DINOv2-small + One-Class SVM)...", flush=True)
gatekeeper = OralGatekeeper()
print(f"ready. accept > {gatekeeper.accept_t:+.4f}, reject <= {gatekeeper.reject_t:+.4f}", flush=True)


@app.get("/")
def index():
    c = gatekeeper.cfg
    return render_template("index.html", accept_far=c["accept_far_cv"], test=c.get("test_clean", {}))


@app.post("/predict")
def predict():
    f = request.files.get("image")
    if f is None or not f.filename:
        return jsonify(error="No image uploaded."), 400
    try:
        im = Image.open(f.stream)
        im.load()
    except (UnidentifiedImageError, OSError):
        return jsonify(error="That file isn't a readable image."), 400

    r = gatekeeper.predict(im)
    buf = io.BytesIO()
    r.pop("model_input").save(buf, "PNG")
    r["model_input"] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return jsonify(r)


if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)), debug=False)
