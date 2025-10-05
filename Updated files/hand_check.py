# hand_check.py
import os
from dotenv import load_dotenv
from hand_detector import HandDetector
from gemini_model import GeminiModel
from gui import start_gui

def main():
    load_dotenv()

    # Build detector + Gemini with rotated keys
    detector = HandDetector(max_hands=1)
    # You can also pass keys explicitly: GeminiModel(api_keys=["k1","k2"])
    model = GeminiModel()

    start_gui(detector, model)

if __name__ == "__main__":
    main()
