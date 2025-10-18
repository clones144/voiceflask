# app.py — Flask relay to llama.cpp + Piper speech output
# Run: python3 app.py
# Requirements: pip install flask requests sounddevice numpy
# Piper binary and voice files must be in ~/piper/voices/<voice_name>/

from flask import Flask, request, jsonify
import requests, subprocess, os, json, tempfile, sounddevice as sd
import numpy as np
import wave
import gzip, io

app = Flask(__name__)

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
LLAMA_URL = os.environ.get("LLAMA_URL", "http://127.0.0.1:8080/completion")
PIPER_BIN = os.environ.get("PIPER_BIN", str(os.path.expanduser("~/piper/piper")))
VOICE_PATH = os.environ.get(
    "VOICE_PATH",
    str(os.path.expanduser("~/piper/voices/en_US-amy-medium.onnx")),
)
VOICE_CONFIG = os.environ.get(
    "VOICE_CONFIG",
    str(os.path.expanduser("~/piper/voices/en_US-amy-medium.onnx.json")),
)
LLAMA_TIMEOUT = 15
# ----------------------------------------------------------------------------


def speak_with_piper(text: str):
    """Generate and play audio using Piper locally."""
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmpfile:
            tmpname = tmpfile.name
        cmd = [
            PIPER_BIN,
            "--model", VOICE_PATH,
            "--config", VOICE_CONFIG,
            "--output_file", tmpname,
        ]
        subprocess.run(cmd, input=text.encode("utf-8"), check=True)
        # Play WAV directly
        with wave.open(tmpname, "rb") as wf:
            data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
            sd.play(data, wf.getframerate())
            sd.wait()
        os.remove(tmpname)
        return True
    except Exception as e:
        print(f"[Piper error] {e}")
        return False


@app.route("/submit_text", methods=["POST"])
def submit_text():
    """Accepts JSON {'text': '...'} and forwards it to llama.cpp, then speaks."""
    data = request.get_json(force=True, silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify(error="No text provided"), 400

    # Chat vs. completion payload
    if "chat" in LLAMA_URL:
        payload = {"messages": [{"role": "user", "content": text}], "n_predict": 256}
    else:
        payload = {"prompt": text, "n_predict": 256}

    try:
        r = requests.post(
            LLAMA_URL,
            json=payload,
            headers={"Accept-Encoding": "gzip"},
            timeout=LLAMA_TIMEOUT,
        )
        r.raise_for_status()
    except Exception as e:
        return jsonify(error=str(e)), 502

    # Handle gzip replies
    content = r.content
    if r.headers.get("Content-Encoding", "") == "gzip":
        try:
            content = gzip.GzipFile(fileobj=io.BytesIO(content)).read()
        except Exception as e:
            return jsonify(error=f"Failed to decompress gzip: {e}"), 502

    try:
        reply_json = json.loads(content.decode("utf-8"))
    except Exception:
        return jsonify(error="llama.cpp returned non-JSON", body=content[:500].decode()), 502

    # Extract main reply text
    reply_text = (
        reply_json.get("content")
        or reply_json.get("completion")
        or reply_json.get("choices", [{}])[0].get("message", {}).get("content")
        or ""
    ).strip()

    # Speak it aloud
    if reply_text:
        speak_with_piper(reply_text)

    return jsonify({"reply": reply_text})


@app.route("/health")
def health():
    return jsonify(ok=True, llama_url=LLAMA_URL, piper=PIPER_BIN)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5005, debug=True)

