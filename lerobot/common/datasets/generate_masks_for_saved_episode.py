import numpy as np
import cv2
import os
from lerobot.server.grounded_sam2_client import send_frame_npy, end_session, start_session
from lerobot.common.datasets.extra_sensor_utils import safe_png_read
import sys
sys.path.append('/home/${PC_USER}/Projects/MSRA_robotic_wireless/library')
sys.path.append('/home/${PC_USER}/Projects/MSRA_robotic_wireless/featureMapCreator')
from synthesize_feature_map_from_radar import rotate_and_crop_cv2


def synthesize_mask_for_dir(
    image_dir: str,
    masks: np.ndarray = None,
    prompt: str = 'red drink'
) -> np.ndarray:
    # Get all image files in the directory, sorted
    image_files = sorted([
        os.path.join(image_dir, fname)
        for fname in os.listdir(image_dir)
        if fname.lower().endswith(('.png', '.jpg', '.jpeg'))
    ])
    if not image_files:
        print(f"No images found in {image_dir}")
        return None

    # Read first image to get cropping parameters
    bgr = cv2.imread(image_files[0], cv2.IMREAD_COLOR)
    seg_bgr = rotate_and_crop_cv2(bgr, angle=0, x0_rel=0.20, x1_rel=0.73, y0_rel=0.08, y1_rel=0.55)
    bg_bgr  = rotate_and_crop_cv2(bgr, angle=0, x0_rel=0.18, x1_rel=0.77, y0_rel=0.07, y1_rel=0.85)

    H_full, W_full = bgr.shape[:2]
    x0_s, y0_s = 0.20, 0.08
    x0_b, y0_b = 0.18, 0.07
    off_x = int((x0_s - x0_b) * W_full)
    off_y = int((y0_s - y0_b) * H_full)

    mh, mw = seg_bgr.shape[:2]
    bh, bw = bg_bgr.shape[:2]
    intended_hw = None

    if masks is None:
        masks = np.zeros((len(image_files), bh, bw), dtype=bool)
        session_id = start_session(prompt=prompt, detection_interval=20, device="cuda")
        print(f"Started session {session_id}")
        for idx, fname in enumerate(image_files):
            if intended_hw is None:
                img_bgr, intended_hw = safe_png_read(fname, None)
            else:
                img_bgr = safe_png_read(fname, intended_hw)
            seg_bgr = rotate_and_crop_cv2(img_bgr, angle=0, x0_rel=0.20, x1_rel=0.73, y0_rel=0.08, y1_rel=0.55)
            seg_rgb = cv2.cvtColor(seg_bgr, cv2.COLOR_BGR2RGB)
            mask = send_frame_npy(session_id, seg_rgb)
            mask_bg = np.zeros((bh, bw), dtype=mask.dtype)
            y0 = max(0, off_y); x0 = max(0, off_x)
            y1 = min(bh, off_y + mh); x1 = min(bw, off_x + mw)
            sy0 = max(0, -off_y); sx0 = max(0, -off_x)
            if (y1 > y0) and (x1 > x0):
                mask_bg[y0:y1, x0:x1] = mask[sy0:sy0+(y1-y0), sx0:sx0+(x1-x0)]
            masks[idx] = mask_bg
            print(f"frame {idx+1}/{len(image_files)} processed, mask: {np.sum(mask_bg)} pixels")
        end_session(session_id)
        print(f"Session {session_id} ended, masks synthesized for {len(image_files)} frames.")
    return masks

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    episode = 0
    input_dir = f'/home/${PC_USER}/.cache/huggingface/lerobot/${HF_USER}/acoustic_phone_v1/images/observation.images.top/episode_{episode:06d}'
    output_dir = f'/home/${PC_USER}/.cache/huggingface/lerobot/${HF_USER}/acoustic_phone_v1/masks/'
    # prompt = 'white box. white styrofoam. white retangular.'
    # prompt = 'white towel. yellow towel. white cloth. yellow cloth.'
    prompt = 'white cloth. phone.'
    os.makedirs(output_dir, exist_ok=True)
    masks = synthesize_mask_for_dir(input_dir, masks=None, prompt=prompt)
    if masks is not None:
        np.savez_compressed(os.path.join(output_dir, f'masks_{episode:06d}.npz'), masks=masks)
        print(f"Synthesized masks saved to {os.path.join(output_dir, f'masks_{episode:06d}.npz')}")