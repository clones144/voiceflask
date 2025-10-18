# app.py — Flask relay to llama.cpp with gzip support
# Run:  python3 app.py
# Then POST to: http://127.0.0.1:5005/submit_text

from flask import Flask, request, jsonify
import requests, os, gzip, io

app = Flask(__name__)

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
LLAMA_URL = os.environ.get("LLAMA_URL", "http://127.0.0.1:8080/completion")
LLAMA_TIMEOUT = float(os.environ.get("LLAMA_TIMEOUT", "15"))  # seconds
# ----------------------------------------------------------------------------


@app.route("/health", methods=["GET"])
def health():
    """Simple health check endpoint."""
    return jsonify(ok=True, llama_url=LLAMA_URL)


@app.route("/submit_text", methods=["POST"])
def submit_text():
    """Accepts JSON {'text': '...'} and forwards it to llama.cpp."""
    data = request.get_json(force=True, silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify(error="No text provided"), 400

    # Build payload depending on endpoint type
    if "chat" in LLAMA_URL:
        payload = {"messages": [{"role": "user", "content": text}], "n_predict": 256}
    else:
        payload = {"prompt": text, "n_predict": 256}

    try:
        # Request with gzip header
        r = requests.post(
            LLAMA_URL,
            json=payload,
            headers={"Accept-Encoding": "gzip"},
            timeout=LLAMA_TIMEOUT,
        )
        r.raise_for_status()
    except requests.exceptions.Timeout:
        return jsonify(error=f"Timeout contacting {LLAMA_URL}"), 504
    except requests.exceptions.ConnectionError as e:
        return jsonify(error=f"Cannot connect to llama.cpp: {e}"), 502
    except requests.exceptions.RequestException as e:
        return jsonify(error=f"HTTP error: {e}"), 500

    # Try to handle gzipped content manually if needed
    content = r.content
    if r.headers.get("Content-Encoding", "") == "gzip":
        try:
            content = gzip.GzipFile(fileobj=io.BytesIO(content)).read()
        except Exception as e:
            return jsonify(error=f"Failed to decompress gzip: {e}"), 502

    # Parse JSON if possible
    try:
        response_json = r.json()
    except Exception:
        try:
            response_json = requests.utils.json.loads(content.decode("utf-8"))
        except Exception:
            return jsonify(error="llama.cpp returned non-JSON", body=content[:500].decode("utf-8", "ignore")), 502

    return jsonify(response_json)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5005, debug=True)

