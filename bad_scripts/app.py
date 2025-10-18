#!/usr/bin/env python3
import os
import io
import subprocess
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from queue import Queue, Empty


app = Flask(__name__, static_folder='static', static_url_path='/')
app.url_map.strict_slashes = False  # accept /enqueue and /enqueue/
CORS(app)  # allow bookmarklet/userscripts to POST/GET from any site

# ===== Piper config =====
PIPER_BIN   = os.environ.get("PIPER_BIN", os.path.expanduser("~/.local/bin/piper"))  # or "~/piper" if you used the tarball
PIPER_MODEL = os.environ.get("PIPER_MODEL", os.path.expanduser("~/piper_models/en_US-amy-medium.onnx"))

# Print paths on startup for easy debugging
print("PIPER_BIN  =", PIPER_BIN)
print("PIPER_MODEL=", PIPER_MODEL)

def synth_piper(text: str) -> bytes:
    """Run Piper CLI and return WAV bytes."""
    if not os.path.isfile(PIPER_BIN):
        raise RuntimeError(f"Piper binary not found: {PIPER_BIN}")
    if not os.path.isfile(PIPER_MODEL):
        raise RuntimeError(f"Piper model not found: {PIPER_MODEL}")
    proc = subprocess.run(
        [PIPER_BIN, "--model", PIPER_MODEL, "--output_file", "-"],
        input=text.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True
    )
    return proc.stdout

# ===== Simple queue (for bookmarklet/userscripts) =====
msg_queue = Queue()

@app.get("/")
def index():
    return app.send_static_file("index.html")

# Accept POST (JSON) and GET (?text=...) so the bookmarklet can navigate (avoids https->http fetch blocking)
@app.route("/enqueue", methods=["POST", "GET", "OPTIONS"])
def enqueue():
    print("ENQUEUE", request.method, request.path, request.query_string_decode())
    if request.method == "GET":
        text = (request.args.get("text") or "").strip()
    else:
        data = request.get_json(silent=True) or {}
        text = (data.get("text") or "").strip()

    if not text:
        # For GET, return a tiny page so the popup can close gracefully
        if request.method == "GET":
            return (
                "<!doctype html><title>No text</title>"
                "<p>No text provided.</p>"
                "<script>setTimeout(()=>window.close(),400);</script>",
                400,
                {"Content-Type": "text/html"},
            )
        return jsonify({"ok": False, "error": "empty text"}), 400

    msg_queue.put(text)

    if request.method == "GET":
        return (
            "<!doctype html><title>Sent</title>"
            "<p>Sent to avatar. You can close this tab.</p>"
            "<script>setTimeout(()=>window.close(),150);</script>",
            200,
            {"Content-Type": "text/html"},
        )
    return jsonify({"ok": True})
from flask import Flask, request, jsonify
import requests

app = Flask(__name__)

# accept both /llama and /llama/ as POST
@app.route("/llama", methods=["POST"])
@app.route("/llama/", methods=["POST"])
def llama():
    data = request.get_json(force=True, silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify(error="empty text"), 400

    # llama.cpp classic endpoint; change if yours uses /chat/completions
    r = requests.post(
        "http://127.0.0.1:8080/completion",
        json={"prompt": text, "n_predict": 256, "temperature": 0.7}
    )
    return jsonify(r.json())

@app.get("/dequeue")
def dequeue():
    try:
        text = msg_queue.get_nowait()
    except Empty:
        text = None
    return jsonify({"text": text})

# Piper-only TTS; allow GET (?text=...) for quick CLI/browser tests, and POST (JSON) for the web UI
@app.route("/tts", methods=["POST", "GET", "OPTIONS"])
def tts():
    if request.method == "GET":
        text = (request.args.get("text") or "").strip()
    else:
        data = request.get_json(silent=True) or {}
        text = (data.get("text") or "").strip()

    if not text:
        return jsonify({"ok": False, "error": "empty text"}), 400

    try:
        wav_bytes = synth_piper(text)
        return send_file(
            io.BytesIO(wav_bytes),
            mimetype="audio/wav",
            as_attachment=False,
            download_name="tts.wav"
        )
    except subprocess.CalledProcessError as e:
        return jsonify({"ok": False, "error": e.stderr.decode("utf-8", "ignore")}), 500
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

@app.get("/health")
def health():
    ok = os.path.isfile(PIPER_BIN) and os.path.isfile(PIPER_MODEL)
    return jsonify({
        "ok": ok,
        "piper_bin": PIPER_BIN,
        "piper_model": PIPER_MODEL
    })

if __name__ == "__main__":
    # Bind only to localhost for safety
    app.run(host="127.0.0.1", port=5005, debug=False)

