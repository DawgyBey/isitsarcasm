import joblib
from flask import Flask, render_template, request, jsonify

from text_utils import clean_text

app = Flask(__name__)

model = joblib.load("sarcasm_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    text = (request.get_json(silent=True) or {}).get("text", "").strip()
    if not text:
        return jsonify({"error": "Please type a sentence."}), 400

    vec = vectorizer.transform([clean_text(text)])
    prob = model.predict_proba(vec)[0][1]   # chance of sarcasm

    return jsonify({
        "sarcastic": bool(prob >= 0.5),
        "sarcasm_percent": round(prob * 100, 1),
    })


if __name__ == "__main__":
    app.run(debug=True)
