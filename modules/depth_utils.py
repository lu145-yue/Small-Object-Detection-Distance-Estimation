import numpy as np

def get_roi_distance(depth_roi):
    """
    Calculate distance from depth ROI using median or mean filtering.
    """
    valid = depth_roi[depth_roi > 0]
    if len(valid) == 0:
        return None
    ratio = len(valid) / depth_roi.size
    if ratio < 0.3:
        return None
    return np.median(valid) if ratio > 0.7 else np.mean(valid)
