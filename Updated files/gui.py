# gui.py
import tkinter as tk
from tkinter import Label, Button
from PIL import Image, ImageTk
import cv2
import time
import json
import os
from collections import deque
from hand_detector import HandDetector

MAP = {
    "A": "Burger",
    "B": "Pizza",
    "C": "Hotdog",
    "D": "DONE"
}

def _next_client_id(path: str) -> int:
    if not os.path.exists(path):
        return 1
    try:
        with open(path, "r") as f:
            data = json.load(f)
        # keys like "Client 1", "Client 2", ...
        mx = 0
        for k in data.keys():
            try:
                n = int(k.split()[-1])
                mx = max(mx, n)
            except Exception:
                pass
        return mx + 1 if mx > 0 else 1
    except Exception:
        return 1

def _save_order(order_list, path="order.json"):
    data = {}
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                data = json.load(f)
        except Exception:
            data = {}
    cid = _next_client_id(path)
    data[f"Client {cid}"] = order_list
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return cid

def start_gui(detector: HandDetector, model):
    root = tk.Tk()
    root.title("AI Drive-Through Ordering System")
    root.attributes("-fullscreen", True)
    root.configure(bg="#121212")

    # Header
    header = Label(root, text="AI Drive-Through Ordering System",
                   font=("Helvetica", 24, "bold"), bg="#121212", fg="#ffffff")
    header.pack(pady=10)

    # Video area
    video_label = Label(root, bg="#121212")
    video_label.pack(pady=10)

    # Status lines (minimal)
    added_label = Label(root, text="", font=("Helvetica", 18),
                        bg="#121212", fg="#9be7ff")
    added_label.pack(pady=6)

    order_label = Label(root, text="Order: []", font=("Helvetica", 18),
                        bg="#121212", fg="#ffffff")
    order_label.pack(pady=4)

    # Controls (Close + Cancel)
    control_frame = tk.Frame(root, bg="#121212")
    control_frame.pack(pady=8)

    def close_app():
        cap.release()
        root.destroy()

    def cancel_order():
        order.clear()
        order_label.config(text="Order: []")
        added_label.config(text="🗑️ Order cleared")

    Button(control_frame, text="Cancel", command=cancel_order,
           font=("Helvetica", 14), bg="#424242", fg="#ffffff",
           activebackground="#616161", activeforeground="#ffffff").pack(side="left", padx=8)

    Button(control_frame, text="Close", command=close_app,
           font=("Helvetica", 14), bg="#d32f2f", fg="#ffffff",
           activebackground="#b71c1c", activeforeground="#ffffff").pack(side="left", padx=8)

    # Video capture
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    # Ordering state
    order = []
    recent = deque(maxlen=5)
    last_added = ""
    last_req_time = 0
    detect_interval = 0.25  # seconds between prediction attempts
    box_size = 320

    def frame_loop():
        nonlocal last_added, last_req_time

        ok, frame = cap.read()
        if not ok:
            video_label.after(10, frame_loop)
            return

        # Draw detection square at center
        h, w, _ = frame.shape
        x0 = (w - box_size) // 2
        y0 = (h - box_size) // 2
        x1 = x0 + box_size
        y1 = y0 + box_size
        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
        cv2.putText(frame, "Center hand here", (x0, y0 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Hand detection (RGB → MediaPipe)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = detector.detect(rgb)

        label_now = "—"
        if results.multi_hand_landmarks and time.time() - last_req_time >= detect_interval:
            hand = results.multi_hand_landmarks[0]
            # draw skeleton
            detector.draw(frame, hand)

            # crop to hand & send to Gemini
            crop = detector.crop(frame, hand, margin=35)
            last_req_time = time.time()
            label, _conf = model.predict(crop)  # "A" | "B" | "C" | "D" | "?"
            label_now = label

            # Simple voting to reduce jitter
            if label in {"A", "B", "C", "D"}:
                recent.append(label)
                if len(recent) >= 3 and len(set(recent)) == 1:
                    # stable label
                    if label in {"A", "B", "C"}:
                        item = MAP[label]
                        if item != last_added:
                            order.append(item)
                            last_added = item
                            print(f"🛒 Added: {item}")
                            added_label.config(text=f"🛒 Added: {item}")
                            order_label.config(text=f"Order: {order}")
                    elif label == "D":
                        # finalize
                        if order:
                            cid = _save_order(order, "order.json")
                            added_label.config(text=f"✅ Saved as Client {cid}")
                            print(f"Saved Client {cid}: {order}")
                            order.clear()
                            order_label.config(text=f"Order: {order}")
                        recent.clear()

        # Push frame to Tk
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        video_label.imgtk = imgtk
        video_label.configure(image=imgtk)

        video_label.after(10, frame_loop)

    frame_loop()
    root.mainloop()
