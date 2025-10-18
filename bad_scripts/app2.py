from flask import Flask, request, jsonify
import requests

app = Flask(__name__)

@app.route("/submit_text", methods=["POST"])
def submit_text():
    data = request.get_json(force=True)
    text = data.get("text", "").strip()
    if not text:
        return jsonify(error="no text"), 400

    # forward to your local llama.cpp endpoint
    r = requests.post(
        "http://127.0.0.1:8080/completion",
        json={"prompt": text, "n_predict": 256}
    )
    return jsonify(r.json())

if __name__ == "__main__":
    app.run(port=5005, debug=True)

