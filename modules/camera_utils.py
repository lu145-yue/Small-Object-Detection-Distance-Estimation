import pyrealsense2 as rs

def init_camera():
    """
    Initialize Intel RealSense camera with color, depth, accel, and gyro streams.
    """
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.accel)
    config.enable_stream(rs.stream.gyro)
    pipeline.start(config)
    return pipeline
