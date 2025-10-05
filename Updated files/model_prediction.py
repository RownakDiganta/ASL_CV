import json
import time
from utils import ensure_directory

ORDER_PATH = "order.json"
MENU = {
    "A": "🍔 Burger",
    "B": "🌭 Hotdog",
    "C": "🍕 Pizza",
    "D": "✅ Done"
}

client_id = "Client 1"
orders = []

def handle_prediction(model, frame):
    global orders
    label = model.predict(frame)
    if not label or label not in MENU:
        return None, orders

    item = MENU[label]

    if label == "D":
        print("✅ Order complete:", orders)
        save_order()
        orders = []
        return "Order Completed!", []
    else:
        orders.append({"item": item, "time": time.strftime("%H:%M:%S")})
        print(f"🛒 Added: {item}")
        return item, orders

def save_order():
    ensure_directory(".")
    try:
        with open(ORDER_PATH, "r") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        data = {}

    data[client_id] = orders

    with open(ORDER_PATH, "w") as f:
        json.dump(data, f, indent=4)
