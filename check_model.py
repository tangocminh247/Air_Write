"""Download and validate the hand model on an empty frame, without opening webcam."""
import mediapipe as mp
import numpy as np
import requests
from app import ROOT, MODEL_URL

model = ROOT / 'models' / 'hand_landmarker.task'
if not model.exists():
    model.parent.mkdir(exist_ok=True)
    response = requests.get(MODEL_URL, timeout=(10, 60))
    response.raise_for_status()
    temporary = model.with_suffix('.tmp')
    temporary.write_bytes(response.content)
    temporary.replace(model)
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_buffer=model.read_bytes()),
    running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2)
with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
    result = detector.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((540, 960, 3), dtype=np.uint8)), 1)
    assert result.hand_landmarks == []
print('Hand Landmarker model loaded and inference completed: PASS')
