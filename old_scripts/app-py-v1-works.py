# app.py — Flask + llama.cpp (chat endpoint) + optional Piper TTS

from flask import Flask, request, jsonify, render_template_string
import subprocess, os, json, tempfile
import requests
import numpy as np
import wave, gzip, io

# Audio is optional: gracefully degrade if PortAudio/sounddevice isn't available
try:
    import sounddevice as sd
except Exception as e:
    sd = None
    print(f"[audio disabled] {e}")

app = Flask(__name__)

# --------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------
# Prefer OpenAI-compatible chat endpoint; still supports legacy /completion.
LLAMA_URL = os.environ.get("LLAMA_URL", "http://127.0.0.1:8080/v1/chat/completions")
LLAMA_TIMEOUT = int(os.environ.get("LLAMA_TIMEOUT", "120"))

# Piper (optional)
PIPER_BIN = os.environ.get("PIPER_BIN", os.path.expanduser("~/piper/piper"))
VOICE_PATH = os.environ.get("VOICE_PATH", os.path.expanduser("~/piper/voices/en_US-amy-medium.onnx"))
VOICE_CONFIG = os.environ.get("VOICE_CONFIG", os.path.expanduser("~/piper/voices/en_US-amy-medium.onnx.json"))
# --------------------------------------------------------------------


def speak_with_piper(text: str) -> bool:
    """Generate and play speech locally using Piper (if available)."""
    try:
        if not sd:
            return False
        if not (os.path.isfile(PIPER_BIN) and os.path.isfile(VOICE_PATH) and os.path.isfile(VOICE_CONFIG)):
            return False

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmpfile:
            tmpname = tmpfile.name

        cmd = [
            PIPER_BIN,
            "--model", VOICE_PATH,
            "--config", VOICE_CONFIG,
            "--output_file", tmpname,
        ]
        subprocess.run(cmd, input=text.encode("utf-8"), check=True)

        # Play WAV through PortAudio
        with wave.open(tmpname, "rb") as wf:
            data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
            sd.play(data, wf.getframerate())
            sd.wait()
        os.remove(tmpname)
        return True
    except Exception as e:
        print(f"[Piper error] {e}")
        return False


@app.route("/")
def index():
    """Serve a simple test UI."""
    html = """
    <!DOCTYPE html>
    <html>
    <head>
      <title>VoiceFlask Test</title>
      <style>
        body { font-family: sans-serif; margin: 3em; }
        textarea { width: 100%; height: 120px; font-size: 1.1em; }
        button { font-size: 1.1em; padding: 0.4em 1em; margin-top: 1em; }
        #reply { margin-top: 2em; font-style: italic; white-space: pre-wrap; }
      </style>
    </head>
    <body>
      <h2>VoiceFlask – Speak with Llama + Piper</h2>
      <textarea id="text" placeholder="Type something for Llama..."></textarea><br>
      <button onclick="send()">Send</button>
      <div id="reply"></div>
      <script>
        async function send() {
          const text = document.getElementById('text').value.trim();
          if(!text) return alert("Type something first.");
          document.getElementById('reply').innerText = "Processing...";
          const res = await fetch('/submit_text', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text })
          });
          const j = await res.json();
          document.getElementById('reply').innerText = j.reply || (j.error ? "Error: " + j.error : JSON.stringify(j));
        }
      </script>
    </body>
    </html>
    """
    return render_template_string(html)


def _is_chat_url(url: str) -> bool:
    return "/v1/chat/completions" in url


@app.route("/submit_text", methods=["POST"])
def submit_text():
    """Accepts {'text': '...'} and forwards to llama.cpp, then plays via Piper."""
    data = request.get_json(force=True, silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify(error="No text provided"), 400

    # Build payload for llama
    if _is_chat_url(LLAMA_URL):
        payload = {
            "model": "local",
            "messages": [{"role": "user", "content": text}],
            "max_tokens": 96,
            "temperature": 0.7,
            "stream": False
        }
    else:
        payload = {"prompt": text, "n_predict": 96, "stream": False}

    # Call llama.cpp
    try:
        r = requests.post(
            LLAMA_URL,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=(3, LLAMA_TIMEOUT),  # (connect, read)
        )
        r.raise_for_status()
    except Exception as e:
        return jsonify(error=f"Llama connection error: {e}"), 502

    # Handle gzip
    content = r.content
    if r.headers.get("Content-Encoding", "") == "gzip":
        content = gzip.GzipFile(fileobj=io.BytesIO(content)).read()

    # Parse JSON
    try:
        reply_json = json.loads(content.decode("utf-8"))
    except Exception:
        return jsonify(
            error="llama.cpp returned non-JSON",
            body=content[:500].decode(errors="ignore")
        ), 502

    # Extract text across response shapes
    reply_text = (
        reply_json.get("content")
        or reply_json.get("completion")
        or (reply_json.get("choices") or [{}])[0].get("message", {}).get("content")
        or ""
    ).strip()

    # Speak it (synchronously) if possible
    if reply_text:
        speak_with_piper(reply_text)

    return jsonify({"reply": reply_text})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5005, debug=True)

