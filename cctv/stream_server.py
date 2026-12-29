"""Browser me live CCTV (MJPEG) + snapshot. Basic login ke saath.

  http://<pi-ip>:8000               live view
  http://<pi-ip>:8000/snapshot.jpg  ek frame
"""
import threading
import time

import cv2
from flask import Flask, Response, request

import config


class FrameHub:
    """Main loop ka latest annotated frame yahan rehta hai; stream threads yahin se padhte hain."""

    def __init__(self):
        self._lock = threading.Lock()
        self._jpeg = None
        self._stamp = 0

    def publish(self, frame):
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, config.STREAM_JPEG_QUALITY])
        if ok:
            with self._lock:
                self._jpeg = buf.tobytes()
                self._stamp += 1

    def get(self):
        with self._lock:
            return self._jpeg, self._stamp


def _authorized():
    if config.STREAM_NO_AUTH:
        return True
    auth = request.authorization
    return bool(auth and auth.username == config.STREAM_USER and auth.password == config.STREAM_PASS)


def _deny():
    return Response("Login required", 401, {"WWW-Authenticate": 'Basic realm="CCTV"'})


def create_app(hub):
    app = Flask(__name__)

    @app.route("/")
    def index():
        if not _authorized():
            return _deny()
        return ("<!doctype html><html><head><meta name='viewport' content='width=device-width,initial-scale=1'>"
                "<title>CCTV</title></head>"
                "<body style='margin:0;background:#111;color:#eee;font-family:sans-serif'>"
                "<h3 style='padding:8px'>CCTV Live</h3>"
                "<img src='/video_feed' style='width:100%;max-width:960px'></body></html>")

    @app.route("/video_feed")
    def video_feed():
        if not _authorized():
            return _deny()

        def generate():
            last = -1
            while True:
                jpg, stamp = hub.get()
                if jpg is None or stamp == last:
                    time.sleep(0.03)
                    continue
                last = stamp
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"

        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/snapshot.jpg")
    def snapshot():
        if not _authorized():
            return _deny()
        jpg, _ = hub.get()
        if jpg is None:
            return Response("Frame abhi nahi", 503)
        return Response(jpg, mimetype="image/jpeg")

    return app


def start_server(hub):
    if not config.STREAM_NO_AUTH and not config.STREAM_PASS:
        raise RuntimeError("CCTV_PASS .env me set karein (ya test ke liye CCTV_NO_AUTH=1)")
    app = create_app(hub)
    t = threading.Thread(
        target=lambda: app.run(host=config.STREAM_HOST, port=config.STREAM_PORT,
                               threaded=True, use_reloader=False),
        daemon=True)
    t.start()
    print(f"Stream server: port {config.STREAM_PORT}")
    return t
