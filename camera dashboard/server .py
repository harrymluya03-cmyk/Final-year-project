from flask import Flask
from flask_socketio import SocketIO
import cv2
import base64
import threading

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")

# Open laptop camera (0 = default webcam)
camera = cv2.VideoCapture(0)
def camera_stream():
    while True:
        success, frame = camera.read()
        if not success:
            continue

        frame = cv2.resize(frame, (640, 480))
        _, buffer = cv2.imencode(".jpg", frame)
        image_base64 = base64.b64encode(buffer).decode("utf-8")

        socketio.emit("frame", {
            "camera_id": "door_camera",
            "image": image_base64
        })

        socketio.sleep(0.05)  # ~20 FPS

@socketio.on("connect")
def on_connect():
    print("Client connected")

if __name__ == "__main__":
    threading.Thread(target=camera_stream).start()
    socketio.run(app, host="0.0.0.0", port=5000)
