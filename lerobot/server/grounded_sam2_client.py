# test_client_folder
import os
import sys
import cv2
import base64
import requests
import numpy as np
import time
import io
import requests
SERVER = "http://10.168.231.76:3405"
# SERVER = "http://0.0.0.0:8808"
# SERVER = "http://52.183.39.184:7999" # A100

def b64png_to_uint16_mask(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64.encode("ascii"))
    arr = np.frombuffer(raw, dtype=np.uint8)
    mask = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)  # preserves 16-bit
    return mask

def start_session(prompt="person.", detection_interval=20, device="cuda", port=None, host=None):
    if port is None and host is None:
        r = requests.post(f"{SERVER}/start", json={
            "prompt_text": prompt,
            "detection_interval": detection_interval,
            "device": device
        })
    else:
        r = requests.post(f"http://{host}:{port}/start", json={
            "prompt_text": prompt,
            "detection_interval": detection_interval,
            "device": device
        })
    r.raise_for_status()
    return r.json()["session_id"]

def send_frame(session_id: str, img_bgr: np.ndarray, want_meta=False):
    _, img_png = cv2.imencode(".png", img_bgr)
    files = {"image": ("frame.png", img_png.tobytes(), "image/png")}
    data = {
        "session_id": session_id,
        "return_metadata": "true" if want_meta else "false",
        "return_mask": "true",
    }
    r = requests.post(f"{SERVER}/frame", data=data, files=files, timeout=600)
    r.raise_for_status()
    resp = r.json()
    mask = b64png_to_uint16_mask(resp["mask_png_base64"]) if resp.get("mask_png_base64") else None
    meta = resp.get("metadata_json")
    return resp["frame_index"], mask, meta

def end_session(session_id: str):
    r = requests.post(f"{SERVER}/end", json={"session_id": session_id})
    r.raise_for_status()

def send_frame_npy(session_id: str, img_bgr: np.ndarray, timeout=30) -> np.ndarray:
    # encode image to JPG bytes
    ok, buf = cv2.imencode(".jpg", img_bgr)
    if not ok:
        raise RuntimeError("JPEG encode failed")
    files = {"image": ("frame.jpg", buf.tobytes(), "image/jpeg")}
    data = {"session_id": session_id}
    r = requests.post(f"{SERVER}/frame_npy", data=data, files=files, timeout=timeout)
    r.raise_for_status()
    # raw .npy -> boolean mask
    return np.load(io.BytesIO(r.content), allow_pickle=False)  # dtype=bool, shape=(H,W)

def send_frames_npy_batch(session_id: str, imgs_bgr: list, timeout=120, stateless_each=True):
    files = []
    for i, img_bgr in enumerate(imgs_bgr):
        ok, buf = cv2.imencode(".jpg", img_bgr)
        if not ok:
            raise RuntimeError(f"JPEG encode failed for index {i}")
        files.append(("images", (f"frame_{i}.jpg", buf.tobytes(), "image/jpeg")))
    data = {
        "session_id": session_id,
        "stateless_each": "true" if stateless_each else "false",
    }
    r = requests.post(f"{SERVER}/frame_npy_batch", data=data, files=files, timeout=timeout)
    r.raise_for_status()
    z = np.load(io.BytesIO(r.content), allow_pickle=False)
    masks = [z[f"mask_{i}"] for i in range(len(imgs_bgr))]
    return masks  # list of (H,W) bool arrays

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <image_folder>")
        sys.exit(1)

    image_folder = sys.argv[1]
    if not os.path.isdir(image_folder):
        print(f"Error: {image_folder} is not a folder")
        sys.exit(1)

    session_id = start_session(prompt="white clothes. phone.", detection_interval=1, device="cuda")
    print(f"Started session {session_id}")

    try:
        image_files = sorted(
            [f for f in os.listdir(image_folder) if f.lower().endswith((".jpg", ".jpeg", ".png", ".txt"))]
        )
        for idx, fname in enumerate(image_files):
            path = os.path.join(image_folder, fname)
            img_bgr = cv2.imread(path)
            # img_bgr = cv2.resize(img_bgr, (108, 192))   # keep your resize
            if img_bgr is None:
                print(f"Skipping unreadable image: {path}")
                continue
            # img_bgr = np.zeros((480, 640, 3), dtype=np.uint8)  # dummy image for benchmark

            start = time.perf_counter()
            mask_bool = send_frame_npy(session_id, img_bgr)
            # basic stats
            print(f"{fname} → mask {mask_bool.shape}, dtype={mask_bool.dtype}, fg_ratio={mask_bool.mean():.3f}")

            # # optional: visualize & save (white=foreground)
            vis = (mask_bool.astype(np.uint8) * 255)
            if vis.shape[:2] != img_bgr.shape[:2]:
                vis = cv2.resize(vis, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(os.path.join(image_folder, f"mask_{idx:04d}.png"), vis)

            # # optional: overlay check
            overlay = img_bgr.copy()
            overlay[vis > 0] = (0.4 * overlay[vis > 0] + 0.6 * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(image_folder, f"overlay_{idx:04d}.png"), overlay)

            dt = time.perf_counter() - start
            print(f"time={dt:.3f}s, FPS={1.0/dt:.2f}")
            # time.sleep(2)
    finally:
        end_session(session_id)
        print("Session ended.")
