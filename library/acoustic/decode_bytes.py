import numpy as np
from pathlib import Path
import cv2

from featureMapCreator.synthesize_feature_map_from_radar import rotate_and_crop_cv2

WIDTH = 16
HEIGHT = 16

def decode_rgb565(payload: bytes) -> np.ndarray:
    if len(payload) != WIDTH * HEIGHT * 2:
        return None
    dt = ">u2"
    pix = np.frombuffer(payload, dtype=dt).reshape(HEIGHT, WIDTH)
    r = ((pix >> 11) & 0x1F).astype(np.uint16)
    g = ((pix >> 5)  & 0x3F).astype(np.uint16)
    b = ( pix        & 0x1F).astype(np.uint16)
    r = (r * 255 // 31).astype(np.uint8)
    g = (g * 255 // 63).astype(np.uint8)
    b = (b * 255 // 31).astype(np.uint8)
    return np.dstack([b, g, r])  # BGR for OpenCV

def decode_raw_gray8(payload: bytes) -> np.ndarray:
    if len(payload) != WIDTH * HEIGHT:
        return None
    img = np.frombuffer(payload, dtype=np.uint8).reshape(HEIGHT, WIDTH)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

if __name__ == "__main__":
    # top_img = cv2.imread("/home/${PC_USER}/.cache/huggingface/lerobot/${HF_USER}/acoustic_phone/images/observation.images.acoustic/episode_000000/")
    # top_img = rotate_and_crop_cv2(top_img, angle=0,
    #                                x0_rel=.18, x1_rel=.77,
    #                                y0_rel=.07, y1_rel=.85)
    # repeat for all files in the folder:
    folder_dir = Path("/home/${PC_USER}/.cache/huggingface/lerobot/${HF_USER}/acoustic_phone/images/observation.images.acoustic/episode_000002/")
    for acoustic_file in folder_dir.glob("*.npy"):
        acoustic_bytes = np.load(acoustic_file)
        # decoded_image = decode_raw_gray8(acoustic_bytes)
        # decoded_image = cv2.cvtColor(acoustic_bytes, cv2.COLOR_GRAY2BGR)
        print(acoustic_bytes.shape)
        enlarged = cv2.resize(acoustic_bytes, (160, 160), interpolation=cv2.INTER_NEAREST)
        cv2.imshow("Decoded Image", enlarged)
        cv2.waitKey(0)