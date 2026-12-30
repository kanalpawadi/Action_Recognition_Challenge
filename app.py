"""Local demo page:  python app.py  then open http://127.0.0.1:8765"""
import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import joblib

from features import MODEL_FILE, ROOT, extract, load_backbone
from unknown import is_known

PORT = 8765
MAX_BYTES = 100 * 1024 * 1024

saved = joblib.load(MODEL_FILE)
clf = saved["clf"]
backbone = load_backbone()  # loaded once, so each prediction is quicker
lock = threading.Lock()     # one prediction at a time


def predict(data):
    fd, path = tempfile.mkstemp(suffix=".mp4")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        with lock:
            x = extract(path, backbone)
    finally:
        os.remove(path)
    prob = clf.predict_proba([x])[0]
    ranked = sorted(zip(clf.classes_, prob), key=lambda t: -t[1])
    return {"sure": is_known(x, saved["unknown"]),
            "results": [{"label": str(c), "score": float(p)} for c, p in ranked]}


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, kind="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.reply(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        else:
            self.reply(404, {"error": "Not found"})

    def do_POST(self):
        if self.path != "/predict":
            return self.reply(404, {"error": "Not found"})
        size = int(self.headers.get("Content-Length") or 0)
        if not 0 < size <= MAX_BYTES:
            self.close_connection = True
            return self.reply(400, {"error": "Choose a video under 100 MB."})
        try:
            self.reply(200, predict(self.rfile.read(size)))
        except ValueError:
            self.reply(400, {"error": "This file could not be read as a video."})
        except Exception as e:
            print("prediction failed:", repr(e))
            self.reply(500, {"error": "Prediction failed. See the terminal for details."})


if __name__ == "__main__":
    ThreadingHTTPServer.allow_reuse_address = False
    print(f"Open http://127.0.0.1:{PORT}  (Ctrl+C to stop)", flush=True)
    try:
        ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
    except KeyboardInterrupt:
        pass
