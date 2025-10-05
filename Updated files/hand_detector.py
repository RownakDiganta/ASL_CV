# hand_detector.py
import cv2
import mediapipe as mp

class HandDetector:
    def __init__(self, max_hands=1):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(max_num_hands=max_hands)
        self.drawer = mp.solutions.drawing_utils

    def detect(self, frame_rgb):
        """
        Returns (detected: bool, landmarks, annotated_bgr)
        """
        results = self.hands.process(frame_rgb)
        return results

    def draw(self, bgr, hand_landmarks):
        self.drawer.draw_landmarks(
            bgr, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
        )

    def crop(self, bgr, hand_landmarks, margin=30):
        h, w, _ = bgr.shape
        xs = [int(lm.x * w) for lm in hand_landmarks.landmark]
        ys = [int(lm.y * h) for lm in hand_landmarks.landmark]
        x0 = max(0, min(xs) - margin)
        x1 = min(w, max(xs) + margin)
        y0 = max(0, min(ys) - margin)
        y1 = min(h, max(ys) + margin)
        return bgr[y0:y1, x0:x1]
