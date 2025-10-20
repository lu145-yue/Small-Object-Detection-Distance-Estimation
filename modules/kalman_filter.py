import numpy as np
from filterpy.kalman import KalmanFilter

class BoltDistanceEstimator:
    """
    Kalman filter-based distance estimator for bolt detection.
    """
    def __init__(self):
        self.kf = KalmanFilter(dim_x=2, dim_z=1)
        self.kf.x = np.array([0., 0.])  # Initial distance & velocity
        self.kf.F = np.array([[1., 1.], [0., 1.]])
        self.kf.H = np.array([[1., 0.]])
        self.kf.P *= 100.
        self.kf.R = 0.1

    def update(self, measured_distance, is_moving):
        self.kf.Q = np.array([[0.1, 0.], [0., 0.5 if is_moving else 0.01]])
        self.kf.predict()
        self.kf.update(measured_distance)
        return self.kf.x[0]
