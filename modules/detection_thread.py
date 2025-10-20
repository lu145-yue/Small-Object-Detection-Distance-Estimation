import cv2
import time
import numpy as np
import pyrealsense2 as rs
from modules.motion_detector import MotionDetector
from modules.kalman_filter import BoltDistanceEstimator
from modules.depth_utils import get_roi_distance

def detect_bolts(pipeline, model):
    """
    Run YOLOv8 + RealSense bolt detection with IMU-based motion compensation
    and Kalman-filtered distance estimation.
    """
    cv2.namedWindow("Bolt Detection", cv2.WINDOW_NORMAL)
    motion_detector = MotionDetector()
    estimator = BoltDistanceEstimator()

    print("Waiting for IMU initialization... (Please stay still)")
    for _ in range(30):  # Calibrate IMU baseline
        frames = pipeline.wait_for_frames()
        accel_frame = frames.first_or_default(rs.stream.accel)
        if accel_frame:
            motion_detector.calibrate(accel_frame.as_motion_frame().get_motion_data())
            break
        time.sleep(0.1)
    print("IMU self-calibration completed")

    while True:
        start_time = time.time()
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        accel_frame = frames.first_or_default(rs.stream.accel)
        gyro_frame = frames.first_or_default(rs.stream.gyro)

        if not (color_frame and depth_frame and accel_frame and gyro_frame):
            continue

        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())

        results = model.predict(color_image, verbose=False)

        is_moving = motion_detector.update(
            accel_frame.as_motion_frame().get_motion_data(),
            gyro_frame.as_motion_frame().get_motion_data()
        )

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                roi = depth_image[y1:y2, x1:x2]
                raw_distance = get_roi_distance(roi)
                if raw_distance is None:
                    continue
                smoothed_distance = estimator.update(raw_distance, is_moving)

                distance_m = smoothed_distance / 1000.0
                cv2.rectangle(color_image, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(color_image, f"{distance_m:.2f}m", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

        fps = 1.0 / (time.time() - start_time)
        cv2.putText(color_image, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        cv2.putText(color_image, f"Moving: {is_moving}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255) if is_moving else (0,255,0), 2)

        cv2.imshow("Bolt Detection", color_image)
        if cv2.waitKey(1) == ord('q'):
            break

    pipeline.stop()
    cv2.destroyAllWindows()
