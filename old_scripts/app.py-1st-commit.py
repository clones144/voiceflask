# app.py — Flask + llama.cpp streaming (OpenAI-compatible) + optional near-synced Piper TTS

from flask import Flask, request, jsonify, Response, render_template_string, stream_with_context
import os, json, gzip, io, subprocess, tempfile, queue, threading, re, time
import requests
import numpy as np
import wave

# Audio optional: degrade gracefully if PortAudio/sounddevice or Piper not present
try:
    import sounddevice as sd
except Exception as e:
    sd = None
    print(f"[audio disabled] {e}")

app = Flask(__name__)

# --------------------------------------------------------------------
# Config (env overrides supported)
# --------------------------------------------------------------------
LLAMA_URL = os.environ.get("LLAMA_URL", "http://127.0.0.1:8080/v1/chat/completions")
LLAMA_TIMEOUT = int(os.environ.get("LLAMA_TIMEOUT", "180"))         # generous read-timeout
LLAMA_MAX_TOKENS = int(os.environ.get("LLAMA_MAX_TOKENS", "512"))   # longer replies by default
LLAMA_TEMPERATURE = float(os.environ.get("LLAMA_TEMPERATURE", "0.7"))

# Piper (optional)
PIPER_BIN = os.environ.get("PIPER_BIN", os.path.expanduser("~/piper/piper"))
VOICE_PATH = os.environ.get("VOICE_PATH", os.path.expanduser("~/piper/voices/en_US-amy-medium.onnx"))
VOICE_CONFIG = os.environ.get("VOICE_CONFIG", os.path.expanduser("~/piper/voices/en_US-amy-medium.onnx.json"))

SENTENCE_RE = re.compile(r'([^\n.!?]*[.!?]+(?:\s+|$))', re.UNICODE)

def piper_available() -> bool:
    return sd is not None and os.path.isfile(PIPER_BIN) and os.path.isfile(VOICE_PATH) and os.path.isfile(VOICE_CONFIG)

def piper_say(text: str):
    """
    Synthesize text to WAV via Piper and play it synchronously.
    Runs in a background thread via a queue to keep streaming snappy.
    """
    try:
        # Write to temp wav
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmpfile:
            wav_path = tmpfile.name

        cmd = [PIPER_BIN, "--model", VOICE_PATH, "--config", VOICE_CONFIG, "--output_file", wav_path]
        subprocess.run(cmd, input=text.encode("utf-8"), check=True)

        # Play WAV frames
        with wave.open(wav_path, "rb") as wf:
            data = wf.readframes(wf.getnframes())
            arr = np.frombuffer(data, dtype=np.int16)
            sd.play(arr, wf.getframerate())
            sd.wait()
        os.remove(wav_path)
    except Exception as e:
        print(f"[Piper error] {e}")

# Background speech worker -----------------------------------------------------
speech_q: "queue.Queue[str]" = queue.Queue()
def speech_worker():
    while True:
        chunk = speech_q.get()
        if chunk is None:
            break
        if piper_available():
            piper_say(chunk)
        speech_q.task_done()

_speech_thread = threading.Thread(target=speech_worker, daemon=True)
_speech_thread.start()

# -----------------------------------------------------------------------------

def _yield_sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

def _is_chat_url(url: str) -> bool:
    return "/v1/chat/completions" in url

def llama_stream(text: str):
    """
    Stream tokens from llama.cpp using the OpenAI-compatible streaming format.
    Yields SSE events: {"delta": "..."} and finally {"done": true, "text": "..."}.
    Also pushes sentence-complete chunks to Piper via a background queue (optional).
    """
    # Build payload
    if _is_chat_url(LLAMA_URL):
        payload = {
            "model": "local",
            "messages": [{"role": "user", "content": text}],
            "max_tokens": LLAMA_MAX_TOKENS,
            "temperature": LLAMA_TEMPERATURE,
            "stream": True
        }
        endpoint = LLAMA_URL
    else:
        # Legacy fallback: not OpenAI-compatible, but some builds support SSE-like lines.
        payload = {"prompt": text, "n_predict": LLAMA_MAX_TOKENS, "temperature": LLAMA_TEMPERATURE, "stream": True}
        endpoint = LLAMA_URL

    # Call llama with streaming
    with requests.post(
        endpoint,
        json=payload,
        headers={"Content-Type": "application/json"},
        timeout=(3, LLAMA_TIMEOUT),
        stream=True,
    ) as r:
        r.raise_for_status()

        buffer = []
        full_text = []
        # For near-sync speech: collect sentence-length chunks
        sentence_acc = ""

        # Some servers gzip even when streaming (rare). Handle per-chunk if needed.
        def _iter_lines(resp):
            # requests with stream=True already yields decompressed lines if not gzip-chunked.
            for raw in resp.iter_lines(decode_unicode=False, delimiter=b"\n"):
                if not raw:
                    continue
                yield raw

        for raw_line in _iter_lines(r):
            line = raw_line.decode("utf-8", errors="ignore")
            if line.startswith("data: "):
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                except Exception:
                    continue

                # OpenAI-compatible streaming delta
                delta = ""
                if "choices" in obj and obj["choices"]:
                    ch = obj["choices"][0]
                    if "delta" in ch and "content" in ch["delta"]:
                        delta = ch["delta"]["content"] or ""
                    # Some servers send the full message at once:
                    elif "message" in ch and "content" in ch["message"]:
                        delta = ch["message"]["content"] or ""

                if delta:
                    buffer.append(delta)
                    full_text.append(delta)
                    sentence_acc += delta

                    # Push token(s) to the browser
                    yield _yield_sse({"delta": delta})

                    # If we reached a sentence boundary, enqueue for TTS
                    for m in SENTENCE_RE.finditer(sentence_acc):
                        sentence = m.group(0).strip()
                        if sentence:
                            speech_q.put(sentence)
                    # Keep the tail if last match doesn't end the string
                    last = SENTENCE_RE.sub("", sentence_acc)
                    sentence_acc = last

        # Any residual sentence after stream ends
        residue = sentence_acc.strip()
        if residue:
            speech_q.put(residue)

        final_text = "".join(full_text).strip()
        yield _yield_sse({"done": True, "text": final_text})

@app.route("/")
def index():
    """Simple streaming UI (one button)."""
    html = """
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8"/>
      <title>VoiceFlask Stream</title>
      <style>
        body { font-family: system-ui, sans-serif; margin: 2rem; }
        textarea { width: 100%; height: 120px; font-size: 1.05rem; }
        button { font-size: 1.05rem; padding: .5rem 1rem; margin-top: .75rem; }
        #reply { margin-top: 1.25rem; white-space: pre-wrap; }
        #status { opacity:.7; margin-top:.5rem; font-size:.95rem; }
      </style>
    </head>
    <body>
      <h2>VoiceFlask — Streaming</h2>
      <textarea id="text" placeholder="Type something for Llama…"></textarea><br/>
      <button id="go">Stream & Speak</button>
      <div id="status"></div>
      <div id="reply"></div>

      <script>
        const btn = document.getElementById('go');
        const statusEl = document.getElementById('status');
        const replyEl = document.getElementById('reply');

        btn.addEventListener('click', () => {
          const text = document.getElementById('text').value.trim();
          if (!text) { alert("Type something first."); return; }
          replyEl.textContent = "";
          statusEl.textContent = "Connecting…";
          const es = new EventSource('/stream_text?text=' + encodeURIComponent(text));

          es.onmessage = (ev) => {
            try {
              const data = JSON.parse(ev.data);
              if (data.delta) {
                replyEl.textContent += data.delta;
                statusEl.textContent = "Streaming…";
              } else if (data.done) {
                statusEl.textContent = "Done.";
                es.close();
              }
            } catch (_) {
              // ignore parse errors
            }
          };

          es.onerror = () => {
            statusEl.textContent = "Stream error.";
            es.close();
          };
        });
      </script>
    </body>
    </html>
    """
    return render_template_string(html)

@app.route("/stream_text")
def stream_text():
    """
    SSE endpoint: streams tokens as they arrive and enqueues sentences for TTS.
    Query param: ?text=...   (no body; EventSource uses GET)
    """
    text = (request.args.get("text") or "").strip()
    if not text:
        return jsonify(error="No text provided"), 400

    @stream_with_context
    def _gen():
        # Headers for SSE friendliness
        yield "retry: 2000\n\n"
        for chunk in llama_stream(text):
            yield chunk

    headers = {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache, no-transform",
        "X-Accel-Buffering": "no",  # nginx friendly
        "Connection": "keep-alive",
    }
    return Response(_gen(), headers=headers)

# Back-compat non-streaming endpoint (kept)
@app.route("/submit_text", methods=["POST"])
def submit_text():
    data = request.get_json(force=True, silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify(error="No text provided"), 400

    payload = {
        "model": "local",
        "messages": [{"role": "user", "content": text}],
        "max_tokens": LLAMA_MAX_TOKENS,
        "temperature": LLAMA_TEMPERATURE,
        "stream": False
    }

    try:
        r = requests.post(
            LLAMA_URL,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=(3, LLAMA_TIMEOUT),
        )
        r.raise_for_status()
    except Exception as e:
        return jsonify(error=f"Llama connection error: {e}"), 502

    content = r.content
    if r.headers.get("Content-Encoding", "") == "gzip":
        content = gzip.GzipFile(fileobj=io.BytesIO(content)).read()

    try:
        reply_json = json.loads(content.decode("utf-8"))
    except Exception:
        return jsonify(error="llama.cpp returned non-JSON"), 502

    reply_text = (
        (reply_json.get("choices") or [{}])[0].get("message", {}).get("content")
        or reply_json.get("content")
        or reply_json.get("completion")
        or ""
    ).strip()

    # Speak full reply (non-streaming)
    if reply_text and piper_available():
        piper_say(reply_text)

    return jsonify({"reply": reply_text})


if __name__ == "__main__":
    # Use 0.0.0.0 if you want LAN access; keeping localhost for safety.
    app.run(host="127.0.0.1", port=5005, debug=True, threaded=True)

