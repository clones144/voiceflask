# app.py — Streaming llama.cpp (OpenAI-compatible) + Speak toggle + Save Text/Audio (normalized merge)

from flask import Flask, request, jsonify, Response, render_template_string, stream_with_context
import os, json, gzip, io, subprocess, tempfile, queue, threading, re, contextlib
import requests
import numpy as np
import wave
from datetime import datetime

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

# Storage
STORAGE_DIR = os.path.join(os.path.dirname(__file__), "storage")
os.makedirs(STORAGE_DIR, exist_ok=True)

# Audio normalization target (mono, 16-bit)
AUDIO_RATE = int(os.environ.get("AUDIO_RATE", "22050"))

# Sentence segmentation & filename slugging
SENTENCE_RE = re.compile(r'([^\n.!?]*[.!?]+(?:\s+|$))', re.UNICODE)
WORD_RE = re.compile(r"[A-Za-z0-9]+")

def slug_from_text(text: str, max_words: int = 6) -> str:
    words = WORD_RE.findall(text.strip())
    slug = "_".join(words[:max_words]).lower() or "untitled"
    return (slug[:60].rstrip("_") or "untitled")

def piper_available() -> bool:
    return sd is not None and os.path.isfile(PIPER_BIN) and os.path.isfile(VOICE_PATH) and os.path.isfile(VOICE_CONFIG)

# ---------------------------------------------------------------------------------
# Audio pipeline: collect per-sentence WAVs during streaming, then merge on demand.
# ---------------------------------------------------------------------------------
CURRENT_AUDIO_WAVS: list[str] = []
AUDIO_LOCK = threading.Lock()

def synth_to_wav(text: str) -> str:
    """Synthesize text to a WAV file via Piper and return the path (does not delete)."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmpfile:
        wav_path = tmpfile.name
    cmd = [PIPER_BIN, "--model", VOICE_PATH, "--config", VOICE_CONFIG, "--output_file", wav_path]
    subprocess.run(cmd, input=text.encode("utf-8"), check=True)
    return wav_path

def speak_sentence(text: str):
    """Generate and play one sentence; keep the wav for later saving."""
    try:
        wav_path = synth_to_wav(text)
        # save path for later merge
        with AUDIO_LOCK:
            CURRENT_AUDIO_WAVS.append(wav_path)
        # playback
        with wave.open(wav_path, "rb") as wf:
            data = wf.readframes(wf.getnframes())
            arr = np.frombuffer(data, dtype=np.int16)
            sd.play(arr, wf.getframerate())
            sd.wait()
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
            speak_sentence(chunk)
        speech_q.task_done()

_speech_thread = threading.Thread(target=speech_worker, daemon=True)
_speech_thread.start()
# -----------------------------------------------------------------------------

def _yield_sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

def _is_chat_url(url: str) -> bool:
    return "/v1/chat/completions" in url

def llama_stream(user_text: str, enable_speech: bool):
    """
    Stream tokens from llama.cpp using the OpenAI-compatible streaming format.
    Yields SSE events: {"delta": "..."} and finally {"done": true, "text": "..."}.
    Also pushes sentence-complete chunks to Piper via a background queue (optional).
    """
    # Reset the audio list for this new stream
    with AUDIO_LOCK:
        CURRENT_AUDIO_WAVS.clear()

    # Build payload
    if _is_chat_url(LLAMA_URL):
        payload = {
            "model": "local",
            "messages": [{"role": "user", "content": user_text}],
            "max_tokens": LLAMA_MAX_TOKENS,
            "temperature": LLAMA_TEMPERATURE,
            "stream": True
        }
        endpoint = LLAMA_URL
    else:
        # Legacy fallback
        payload = {"prompt": user_text, "n_predict": LLAMA_MAX_TOKENS, "temperature": LLAMA_TEMPERATURE, "stream": True}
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

        full_text = []
        sentence_acc = ""

        def _iter_lines(resp):
            for raw in resp.iter_lines(decode_unicode=False, delimiter=b"\n"):
                if not raw:
                    continue
                yield raw

        for raw_line in _iter_lines(r):
            line = raw_line.decode("utf-8", errors="ignore")
            if not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                break

            delta = ""
            try:
                obj = json.loads(data_str)
                if "choices" in obj and obj["choices"]:
                    ch = obj["choices"][0]
                    if "delta" in ch and "content" in ch["delta"]:
                        delta = ch["delta"]["content"] or ""
                    elif "message" in ch and "content" in ch["message"]:
                        delta = ch["message"]["content"] or ""
            except Exception:
                continue

            if not delta:
                continue

            # stream to browser
            full_text.append(delta)
            sentence_acc += delta
            yield _yield_sse({"delta": delta})

            # enqueue sentence chunks for speech (if enabled)
            if enable_speech and piper_available():
                for m in SENTENCE_RE.finditer(sentence_acc):
                    sentence = m.group(0).strip()
                    if sentence:
                        speech_q.put(sentence)
                sentence_acc = SENTENCE_RE.sub("", sentence_acc)

        # any leftover sentence
        residue = sentence_acc.strip()
        if enable_speech and piper_available() and residue:
            speech_q.put(residue)

        final_text = "".join(full_text).strip()
        yield _yield_sse({"done": True, "text": final_text})

# ----- WAV normalization & merge ---------------------------------------------

def _to_int16(raw_bytes: bytes, sampwidth: int) -> np.ndarray:
    """Convert raw PCM bytes to little-endian int16 array without using frombuffer(copy=...)."""
    if sampwidth == 2:
        # 16-bit little-endian PCM
        return np.frombuffer(raw_bytes, dtype="<i2")

    if sampwidth == 1:
        # 8-bit unsigned PCM -> signed 16-bit
        u8 = np.frombuffer(raw_bytes, dtype=np.uint8)
        # center to zero and scale to 16-bit
        return ((u8.astype(np.int16) - 128) << 8)

    if sampwidth == 3:
        # 24-bit little-endian PCM -> sign-extended 32-bit -> downshift to 16-bit
        b = np.frombuffer(raw_bytes, dtype=np.uint8)
        a = b.reshape(-1, 3)
        # assemble little-endian 24-bit into 32-bit container
        i32 = (a[:, 0].astype(np.int32) |
               (a[:, 1].astype(np.int32) << 8) |
               (a[:, 2].astype(np.int32) << 16))
        # sign-extend from 24-bit to 32-bit (if bit 23 is set)
        neg = (i32 & 0x00800000) != 0
        i32[neg] -= 1 << 24
        # downshift to 16-bit range
        return (i32 >> 8).astype(np.int16)

    if sampwidth == 4:
        # 32-bit little-endian PCM -> downshift to 16-bit
        i32 = np.frombuffer(raw_bytes, dtype="<i4")
        return (i32 >> 16).astype(np.int16)

    # Fallback: interpret as int16 little-endian
    return np.frombuffer(raw_bytes, dtype="<i2")

def _to_mono(int16_arr: np.ndarray, nchannels: int) -> np.ndarray:
    if nchannels == 1:
        return int16_arr
    reshaped = int16_arr.reshape(-1, nchannels)
    mono = reshaped.mean(axis=1).astype(np.int16)
    return mono

def _resample_int16(mono_arr: np.ndarray, in_rate: int, out_rate: int) -> np.ndarray:
    if in_rate == out_rate or len(mono_arr) == 0:
        return mono_arr
    # simple linear resample (good for speech)
    x_old = np.linspace(0, 1, num=len(mono_arr), endpoint=False)
    x_new = np.linspace(0, 1, num=int(len(mono_arr) * (out_rate / in_rate)), endpoint=False)
    out = np.interp(x_new, x_old, mono_arr.astype(np.float32))
    return out.astype(np.int16)

def _read_wav_normalized(path: str, target_rate: int) -> np.ndarray:
    with contextlib.closing(wave.open(path, "rb")) as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        fr = wf.getframerate()
        n  = wf.getnframes()
        raw = wf.readframes(n)
    int16_arr = _to_int16(raw, sw)
    mono = _to_mono(int16_arr, nch)
    norm = _resample_int16(mono, fr, target_rate)
    return norm

def merge_wavs_to(path_out: str, wav_paths: list[str], target_rate: int = AUDIO_RATE) -> None:
    if not wav_paths:
        raise ValueError("No audio to save.")
    segments = []
    for p in wav_paths:
        try:
            segments.append(_read_wav_normalized(p, target_rate))
        except Exception as e:
            raise ValueError(f"Failed to normalize {os.path.basename(p)}: {e}")
    out = np.concatenate(segments) if len(segments) > 1 else segments[0]
    with contextlib.closing(wave.open(path_out, "wb")) as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # int16
        wf.setframerate(target_rate)
        wf.writeframes(out.tobytes())

def save_text_file(text: str, suggested_slug: str | None = None) -> str:
    slug = suggested_slug or slug_from_text(text)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    filename = f"{slug}-{stamp}.txt"
    path = os.path.join(STORAGE_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path

def save_audio_file(title_text: str | None = None) -> str:
    # snapshot current clips atomically
    with AUDIO_LOCK:
        wavs = list(CURRENT_AUDIO_WAVS)
    if not wavs:
        raise ValueError("No audio collected yet. Stream with Speak enabled first.")
    slug = slug_from_text(title_text or "reply_audio")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = os.path.join(STORAGE_DIR, f"{slug}-{stamp}.wav")
    merge_wavs_to(out_path, wavs, target_rate=AUDIO_RATE)
    # optional: clean up temp sentence WAVs
    with AUDIO_LOCK:
        for p in wavs:
            try:
                os.remove(p)
            except Exception:
                pass
        CURRENT_AUDIO_WAVS.clear()
    return out_path

# ----- Routes -----------------------------------------------------------------

@app.route("/")
def index():
    """Simple streaming UI with Speak toggle + Save buttons."""
    html = """
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8"/>
      <title>VoiceFlask — Streaming</title>
      <style>
        body { font-family: system-ui, sans-serif; margin: 2rem; }
        textarea { width: 100%; height: 120px; font-size: 1.05rem; }
        button { font-size: 1.05rem; padding: .5rem 1rem; margin-top: .5rem; }
        #reply { margin-top: 1rem; white-space: pre-wrap; border: 1px solid #ddd; padding: .75rem; border-radius: .4rem; }
        #status { opacity:.75; margin-top:.5rem; font-size:.95rem; }
        label { margin-left: .5rem; }
        .row { margin-top: .5rem; display: flex; gap: .5rem; flex-wrap: wrap; }
      </style>
    </head>
    <body>
      <h2>VoiceFlask — Streaming</h2>
      <textarea id="text" placeholder="Type something for Llama…"></textarea><br/>
      <div class="row">
        <label><input type="checkbox" id="speak" checked> Speak</label>
      </div>
      <div class="row">
        <button id="go">Stream</button>
        <button id="go_nospeak">Just Stream (no speech)</button>
        <button id="save_text">Save Text</button>
        <button id="save_audio">Save Audio</button>
      </div>
      <div id="status"></div>
      <div id="reply"></div>

      <script>
        const statusEl = document.getElementById('status');
        const replyEl = document.getElementById('reply');

        let lastFinalText = ""; // cache the last finished reply text

        function startStream(speechOn) {
          const text = document.getElementById('text').value.trim();
          if (!text) { alert("Type something first."); return; }
          replyEl.textContent = "";
          statusEl.textContent = "Connecting…";
          const es = new EventSource('/stream_text?text=' + encodeURIComponent(text) + '&speak=' + (speechOn ? '1':'0'));
          es.onmessage = (ev) => {
            try {
              const data = JSON.parse(ev.data);
              if (data.delta) {
                replyEl.textContent += data.delta;
                statusEl.textContent = "Streaming…";
              } else if (data.done) {
                statusEl.textContent = "Done.";
                es.close();
                lastFinalText = data.text || replyEl.textContent;
              }
            } catch (e) { /* ignore */ }
          };
          es.onerror = () => { statusEl.textContent = "Stream error."; es.close(); };
        }

        document.getElementById('go').addEventListener('click', () => {
          const speakOn = document.getElementById('speak').checked;
          startStream(speakOn);
        });
        document.getElementById('go_nospeak').addEventListener('click', () => startStream(false));

        document.getElementById('save_text').addEventListener('click', async () => {
          const body = { text: (lastFinalText || replyEl.textContent || "").trim() };
          if (!body.text) { alert("Nothing to save yet."); return; }
          const res = await fetch('/save_text', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
          const j = await res.json();
          statusEl.textContent = j.error ? ("Save text error: " + j.error) : ("Saved text → " + j.path);
        });

        document.getElementById('save_audio').addEventListener('click', async () => {
          // We use the first words of current text to name the file server-side
          const title = (lastFinalText || replyEl.textContent || "").slice(0, 80);
          const res = await fetch('/save_audio', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ title }) });
          const j = await res.json();
          statusEl.textContent = j.error ? ("Save audio error: " + j.error) : ("Saved audio → " + j.path);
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
    Query params: ?text=...&speak=0/1
    """
    text = (request.args.get("text") or "").strip()
    if not text:
        return jsonify(error="No text provided"), 400

    speak_flag = (request.args.get("speak") == "1")

    @stream_with_context
    def _gen():
        # Headers for SSE friendliness
        yield "retry: 2000\n\n"
        for chunk in llama_stream(text, enable_speech=speak_flag):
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

    # Speak full reply (non-streaming) + keep a single WAV so Save Audio still works
    if reply_text and piper_available():
        try:
            path = synth_to_wav(reply_text)
            with AUDIO_LOCK:
                CURRENT_AUDIO_WAVS.clear()
                CURRENT_AUDIO_WAVS.append(path)
            with wave.open(path, "rb") as wf:
                arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
                sd.play(arr, wf.getframerate()); sd.wait()
        except Exception as e:
            print(f"[Piper error] {e}")

    return jsonify({"reply": reply_text})

# ----- Save endpoints ---------------------------------------------------------

@app.route("/save_text", methods=["POST"])
def route_save_text():
    data = request.get_json(force=True, silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify(error="No text to save"), 400
    try:
        path = save_text_file(text, suggested_slug=slug_from_text(text))
        return jsonify(path=path)
    except Exception as e:
        return jsonify(error=str(e)), 500

@app.route("/save_audio", methods=["POST"])
def route_save_audio():
    data = request.get_json(force=True, silent=True) or {}
    title = (data.get("title") or "").strip()
    try:
        path = save_audio_file(title_text=title)
        return jsonify(path=path)
    except Exception as e:
        return jsonify(error=str(e)), 400

# -----------------------------------------------------------------------------

if __name__ == "__main__":
    # Use 0.0.0.0 for LAN access; localhost for safety.
    app.run(host="127.0.0.1", port=5005, debug=True, threaded=True)

