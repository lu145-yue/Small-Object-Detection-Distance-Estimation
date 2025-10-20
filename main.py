import threading
import time
from ultralytics import YOLO
from modules.camera_utils import init_camera
from modules.detection_thread import detect_bolts

if __name__ == "__main__":
    print("🚀 Bolt Detection and Distance Estimation System Starting...")

    pipeline = init_camera()
    model = YOLO("weights/best.engine", task='detect')  # TensorRT model

    detection_thread = threading.Thread(target=detect_bolts, args=(pipeline, model))
    detection_thread.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("🛑 Stopping...")
        detection_thread.join()
