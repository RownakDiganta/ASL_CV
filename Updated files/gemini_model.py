from google import genai
from google.genai import types
from PIL import Image
import numpy as np
import cv2
import io
import os
import re
import time
from typing import List, Tuple

ALLOWED = {"A", "B", "C", "D"}

def _split_keys(env_val: str) -> List[str]:
    if not env_val:
        return []
    return [k.strip() for k in env_val.split(",") if k.strip()]

class GeminiModel:
    """
    Multi-key Gemini client for ASL A/B/C/D gesture classification.
    Uses strong prompting + JSON response enforcement.
    """
    def __init__(self, api_keys: List[str] | None = None, model_name: str = "gemini-2.0-flash"):
        if api_keys is None:
            api_keys = _split_keys(os.getenv("GEMINI_API_KEYS", ""))
        if not api_keys:
            raise ValueError("⚠️ No GEMINI_API_KEYS found in .env (comma-separated).")

        self.keys = api_keys
        self.i = 0
        self.model_name = model_name
        self.client = genai.Client(api_key=self.keys[self.i])

        self.last_label = "?"
        self.last_call = 0.0
        self.min_gap = 0.9  # seconds between calls

    def _rotate_key(self):
        self.i = (self.i + 1) % len(self.keys)
        self.client = genai.Client(api_key=self.keys[self.i])
        print(f"♻️ Switched to Gemini API key #{self.i+1}")

    def _prep(self, bgr: np.ndarray) -> bytes | None:
        if bgr is None or bgr.size == 0:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        side = max(h, w)
        canvas = np.full((side, side, 3), 255, np.uint8)
        y0 = (side - h)//2
        x0 = (side - w)//2
        canvas[y0:y0+h, x0:x0+w] = rgb
        canvas = cv2.resize(canvas, (256, 256))
        buf = io.BytesIO()
        Image.fromarray(canvas).save(buf, format="JPEG", quality=80)
        return buf.getvalue()

    def _extract_label(self, text: str | None) -> str:
        """
        Extract letter from Gemini response robustly.
        """
        if not text:
            return "?"
        text = text.strip().upper()
        # Try JSON-like outputs first
        match = re.search(r'"?(A|B|C|D)"?', text)
        if match:
            return match.group(1)
        # fallback: first allowed char
        for ch in text:
            if ch in ALLOWED:
                return ch
        return "?"

    def predict(self, cropped_bgr: np.ndarray) -> Tuple[str, float]:
        img = self._prep(cropped_bgr)
        if img is None:
            return self.last_label, 0.0

        if time.time() - self.last_call < self.min_gap:
            return self.last_label, 0.0

        prompt = (
            "You are a precise ASL (American Sign Language) gesture recognizer.\n"
            "Recognize ONLY the following static gestures: A, B, C, or D.\n"
            "- A: Closed fist, thumb on side.\n"
            "- B: All fingers extended together, palm facing front.\n"
            "- C: Hand forms the shape of the letter 'C'.\n"
            "- D: Index finger up, thumb and other fingers form a circle.\n\n"
            "Return ONLY a JSON object like this:\n"
            "{\"gesture\": \"A\"}\n\n"
            "If the gesture is unclear, guess the most likely one (A/B/C/D)."
        )

        for _ in range(len(self.keys)):
            try:
                res = self.client.models.generate_content(
                    model=self.model_name,
                    contents=[
                        types.Part(text=prompt),
                        types.Part(inline_data=types.Blob(mime_type="image/jpeg", data=img))
                    ],
                    config=types.GenerateContentConfig(temperature=0.0),
                )
                self.last_call = time.time()
                label = self._extract_label(res.text)
                if label in ALLOWED:
                    self.last_label = label
                    return label, 0.95
                return "?", 0.0

            except Exception as e:
                msg = str(e)
                if any(err in msg for err in [
                    "RESOURCE_EXHAUSTED", "TooManyRequests", "disconnected", "incomplete"
                ]):
                    print("⚠️ Gemini quota or network issue, rotating key...")
                    self._rotate_key()
                    continue
                print("Gemini error:", e)
                return self.last_label, 0.0

        print("❌ All Gemini keys failed.")
        return self.last_label, 0.0
