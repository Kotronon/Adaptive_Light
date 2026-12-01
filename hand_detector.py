import cv2
import numpy as np
import mediapipe as mp
import time

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_PATH = (
    Path(__file__).parent
    / "models"
    / "hand_landmarker.task"
)


class HandDetector:

    def __init__(self, camera_name="Camera 1"):
        self.camera_name = camera_name
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(MODEL_PATH)
            ),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=4,
            min_hand_detection_confidence=0.2,
            min_hand_presence_confidence=0.2,
            min_tracking_confidence=0.5
        )

        self.detector = (
            vision.HandLandmarker.create_from_options(
                options
            )
        )

        self.last_timestamp = -1

    def detect(self, image, preferred_center=None):

        processed = self.preprocess_glove(image)
        height, width = image.shape[:2]
        full_hands = self._detect_region(
            processed,
            (0, 0, width, height),
            (width, height),
        )

        if preferred_center is None:
            return full_hands

        center_x, center_y = map(int, preferred_center)
        reacquire_distance = 0.06 * np.hypot(width, height)
        if any(
            np.linalg.norm(
                self._palm_center(points)
                - np.asarray(preferred_center)
            ) <= reacquire_distance
            for points in full_hands
        ):
            return full_hands

        side = int(min(max(min(height, width) * 0.75, 320), 560))
        half_side = side // 2
        x1 = max(0, center_x - half_side)
        y1 = max(0, center_y - half_side)
        x2 = min(width, center_x + half_side)
        y2 = min(height, center_y + half_side)

        crop = processed[y1:y2, x1:x2]
        if crop.size == 0:
            return full_hands

        crop_hands = self._detect_region(
            crop,
            (x1, y1, x2, y2),
            (512, 512),
        )

        combined = list(crop_hands)
        duplicate_distance = 0.04 * np.hypot(width, height)
        for points in full_hands:
            palm = self._palm_center(points)
            if all(
                np.linalg.norm(palm - self._palm_center(other))
                > duplicate_distance
                for other in crop_hands
            ):
                combined.append(points)

        return combined

    @staticmethod
    def _palm_center(points):
        return np.mean(points[[0, 5, 9, 13, 17]], axis=0)

    def _detect_region(self, image, bounds, output_size):

        x1, y1, x2, y2 = bounds
        output_width, output_height = output_size
        resized = cv2.resize(
            image,
            (output_width, output_height),
            interpolation=cv2.INTER_LINEAR,
        )

        rgb = cv2.cvtColor(
            resized, cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = max(
            time.monotonic_ns() // 1_000_000,
            self.last_timestamp + 1
        )

        self.last_timestamp = timestamp

        result = self.detector.detect(mp_image)

        source_width = x2 - x1
        source_height = y2 - y1

        hands = []

        for landmarks in result.hand_landmarks:

            points = np.array([
                [
                    x1 + lm.x * source_width,
                    y1 + lm.y * source_height,
                ]
                for lm in landmarks
            ], dtype=np.int32)

            hands.append(points)

        return hands

    def close(self):
        self.detector.close()
        
    def preprocess_glove(self, image):

        hsv = cv2.cvtColor(
            image, cv2.COLOR_BGR2HSV
        )

        lower_blue = np.array([90, 50, 20])
        upper_blue = np.array([140, 255, 255])

        mask = cv2.inRange(
            hsv, lower_blue, upper_blue
        )

        processed = hsv.copy()

        # Change blue hue to skin-like hue
        processed[:, :, 0][mask > 0] = 15

        # Reduce saturation
        processed[:, :, 1][mask > 0] = 100

        # Preserve original brightness

        return cv2.cvtColor(
            processed, cv2.COLOR_HSV2BGR
        )