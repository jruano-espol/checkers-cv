import time

import cv2
import cv2.typing as cv2t
import mediapipe as mp


hand_detector = mp.tasks.vision.HandLandmarker.create_from_options(
    options=mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path="hand_landmarker.task"),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.05,
        min_hand_presence_confidence=0.05,
        min_tracking_confidence=0.01,
    ),
)


def is_hand_on_image(frame: cv2t.MatLike):
    global hand_detector
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=frame_rgb,
    )
    result = hand_detector.detect_for_video(mp_image, timestamp_ms=int(time.time() * 1000))
    return len(result.hand_landmarks) > 0


def close():
    global hand_detector
    hand_detector.close()