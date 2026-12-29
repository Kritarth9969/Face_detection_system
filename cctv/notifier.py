"""Telegram alert (optional). .env me TELEGRAM_TOKEN aur TELEGRAM_CHAT_ID set hon tabhi chalega."""
import threading
import time

import cv2
import requests

import config


class Notifier:
    def __init__(self):
        self.enabled = bool(config.TELEGRAM_TOKEN and config.TELEGRAM_CHAT_ID)
        self._last = {}
        print("Telegram alert: " + ("on" if self.enabled else "off (token/chat id nahi)"))

    def alert(self, key, text, frame=None):
        if not self.enabled:
            return
        now = time.time()
        if now - self._last.get(key, 0) < config.NOTIFY_COOLDOWN_SEC:
            return
        self._last[key] = now
        jpg = None
        if frame is not None:
            ok, buf = cv2.imencode(".jpg", frame)
            jpg = buf.tobytes() if ok else None
        # network slow ho to camera loop na ruke, isliye alag thread me bhejte hain
        threading.Thread(target=self._send, args=(text, jpg), daemon=True).start()

    def _send(self, text, jpg):
        base = f"https://api.telegram.org/bot{config.TELEGRAM_TOKEN}"
        data = {"chat_id": config.TELEGRAM_CHAT_ID}
        try:
            if jpg:
                requests.post(f"{base}/sendPhoto", data={**data, "caption": text},
                              files={"photo": ("snap.jpg", jpg, "image/jpeg")}, timeout=15)
            else:
                requests.post(f"{base}/sendMessage", data={**data, "text": text}, timeout=15)
        except Exception as e:
            print(f"Telegram error: {e}")
