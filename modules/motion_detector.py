import numpy as np
from collections import deque

class MotionDetector:
    """
    Detects motion state using accelerometer and gyroscope data.
    """
    def __init__(self, accel_thresh=0.2, gyro_thresh=0.1, window_size=5):
        self.accel_thresh = accel_thresh
        self.gyro_thresh = gyro_thresh
        self.baseline_accel = None
        self.window_size = window_size
        self.recent_states = deque([False] * window_size, maxlen=window_size)

    def calibrate(self, accel):
        self.baseline_accel = np.array([accel.x, accel.y, accel.z])

    def update(self, accel, gyro):
        if self.baseline_accel is None:
            self.calibrate(accel)

        accel_vec = np.array([accel.x, accel.y, accel.z])
        accel_diff = np.linalg.norm(accel_vec - self.baseline_accel)
        gyro_norm = np.linalg.norm([gyro.x, gyro.y, gyro.z])

        is_moving = accel_diff > self.accel_thresh or gyro_norm > self.gyro_thresh
        self.recent_states.append(is_moving)
        return sum(self.recent_states) > self.window_size // 2
