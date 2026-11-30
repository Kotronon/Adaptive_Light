
import cv2
import numpy as np
from pyorbbecsdk import (
    Context,
    Pipeline,
    Config,
    OBSensorType,
    OBFormat,
)

# Enable Ethernet camera discovery
ctx = Context()
ctx.enable_net_device_enumeration(True)

devices = ctx.query_devices()

if devices.get_count() == 0:
    raise RuntimeError("No camera found")

device = devices.get_device_by_index(0)

print("Camera:", device.get_device_info().get_name())

pipeline = Pipeline(device)
config = Config()

# Configure RGB stream
color_profiles = pipeline.get_stream_profile_list(
    OBSensorType.COLOR_SENSOR
)

color_profile = color_profiles.get_default_video_stream_profile()
config.enable_stream(color_profile)

# Configure depth stream
depth_profiles = pipeline.get_stream_profile_list(
    OBSensorType.DEPTH_SENSOR
)

depth_profile = depth_profiles.get_default_video_stream_profile()
config.enable_stream(depth_profile)

pipeline.enable_frame_sync()
pipeline.start(config)

print("Streams started. Press Q to quit.")

try:
    while True:
        frames = pipeline.wait_for_frames(100)

        if frames is None:
            continue

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        # RGB image
        if color_frame is not None:

            width = color_frame.get_width()
            height = color_frame.get_height()
            fmt = color_frame.get_format()

            data = np.frombuffer(
                color_frame.get_data(), dtype=np.uint8
            )

            color = None

            if fmt == OBFormat.MJPG:
                color = cv2.imdecode(
                    data, cv2.IMREAD_COLOR
                )

            elif fmt == OBFormat.RGB:
                color = data.reshape(height, width, 3)
                color = cv2.cvtColor(
                    color, cv2.COLOR_RGB2BGR
                )

            elif fmt == OBFormat.BGR:
                color = data.reshape(height, width, 3)

            elif fmt == OBFormat.YUYV:
                color = data.reshape(height, width, 2)
                color = cv2.cvtColor(
                    color, cv2.COLOR_YUV2BGR_YUY2
                )

            if color is not None:
                cv2.imshow("RGB", color)

        # Depth image
        if depth_frame is not None:

            depth = np.frombuffer(
                depth_frame.get_data(),
                dtype=np.uint16
            ).reshape(
                depth_frame.get_height(),
                depth_frame.get_width()
            )

            depth_mm = (
                depth.astype(np.float32)
                * depth_frame.get_depth_scale()
            )

            # Visualize distances between 200 and 2000 mm
            depth_vis = np.clip(
                (depth_mm - 200) / 1800 * 255,
                0, 255
            ).astype(np.uint8)

            depth_vis = cv2.applyColorMap(
                depth_vis, cv2.COLORMAP_JET
            )

            depth_vis[depth_mm == 0] = 0

            cv2.imshow("Depth", depth_vis)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
