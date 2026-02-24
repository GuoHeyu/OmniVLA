import argparse
import time
import io

import requests
import numpy as np
from PIL import Image
from matplotlib import pyplot as plt
import cv2

import sys
sys.path.append('/home/${PC_USER}/Projects/MSRA_robotic_wireless/featureMapCreator')
sys.path.append('/home/${PC_USER}/Projects/MSRA_robotic_wireless/featureMapCreator')
from synthesize_feature_map_from_radar import rotate_and_crop_cv2

def test_latency(image_path: str, server_url: str):
    # load image
    img = cv2.imread(image_path)
    img = rotate_and_crop_cv2(img, angle=0, x0_rel=0.20, x1_rel=0.73, y0_rel=0.08, y1_rel=0.55)
    # downsample by scale of 0.2
    img_resize = cv2.resize(img, (int(img.shape[1] * 0.2), int(img.shape[0] * 0.2)), interpolation=cv2.INTER_LANCZOS4)
    # Encode the image to PNG format using cv2
    _, img_encoded = cv2.imencode('.png', img_resize)
    buf = io.BytesIO(img_encoded.tobytes())
    buf.seek(0)

    files = {"image": ("test.png", buf, "image/png")}

    # send + receive
    t0 = time.perf_counter()
    resp = requests.post(f"{server_url}/segment", files=files)
    t1 = time.perf_counter()

    if not resp.ok:
        print("Error:", resp.text)
        return

    print(f"Round-trip: {(t1-t0)*1000:.1f} ms")

    # load dummy zeros array
    arr = np.load(io.BytesIO(resp.content))
    # resize it to the original image size
    # arr = np.resize(arr, (img.height, img.width))
    print(f"Array shape: {arr.shape}, dtype: {arr.dtype}")
    # Display the boolean array
    plt.figure(figsize=(10, 6))
    
    # Show the original image with the mask overlay
    plt.subplot(1, 2, 1)
    plt.imshow(img_resize)
    plt.imshow(arr, cmap='gray', alpha=0.5)
    plt.title("Original Image with Mask Overlay")
    plt.axis('off')
    
    # Show just the boolean mask
    plt.subplot(1, 2, 2)
    plt.imshow(arr, cmap='gray', interpolation='nearest')
    plt.colorbar()
    plt.title(f"Boolean Mask (dtype: {arr.dtype})")
    plt.axis('off')
    
    
    plt.tight_layout()
    plt.show()
    # # Print some statistics about the boolean array
    # print(f"True pixels: {np.sum(arr)} ({np.sum(arr) / arr.size * 100:.2f}%)")
    # print(f"False pixels: {np.sum(~arr)} ({np.sum(~arr) / arr.size * 100:.2f}%)")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image_path", default="/home/${PC_USER}/.cache/huggingface/lerobot/${HF_USER}/testmmWaveRadar/images/observation.images.top/episode_000014/frame_000001.png")
    p.add_argument("--server", "-s", default="http://10.168.231.76:5000",
                   help="segment server URL")
    args = p.parse_args()
    test_latency(args.image_path, args.server)
