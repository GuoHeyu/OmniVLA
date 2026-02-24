#!/usr/bin/env python3
"""
Track an object across a sequence of image frames using the SAM2 object tracker
and save masked outputs to a new directory instead of visualizing.
"""
import os
import warnings
# Set CUDA device before any other imports
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# Suppress attention-related warnings
warnings.filterwarnings("ignore", message=".*Memory efficient kernel not used.*")
warnings.filterwarnings("ignore", message=".*Memory Efficient attention has been runtime disabled.*")
warnings.filterwarnings("ignore", message=".*Flash attention kernel not used.*")
warnings.filterwarnings("ignore", message=".*Expected query, key and value to all be of dtype.*")
warnings.filterwarnings("ignore", message=".*CuDNN attention kernel not used.*")
warnings.filterwarnings("ignore", message=".*Flash Attention kernel failed.*")

import argparse
import cv2
from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from functools import lru_cache
try:
    from sam2.build_sam import build_sam2, build_sam2_object_tracker
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
except ImportError:
    print("SAM2 not found. Please ensure sam2 is installed.")
    build_sam2 = build_sam2_object_tracker = SAM2AutomaticMaskGenerator = None

def az_el_beammap(range_fft,
                  coords_xy,
                  fc_hz,
                  bin_sel,
                  az_grid_deg=np.arange(-30, 31, 1),   # 2° steps
                  el_grid_deg=np.arange(-30, 31, 1)):  # change to suit your FoV
    """
    Beam‑form a sparse 2‑D array.

    Parameters
    ----------
    range_fft   : ndarray, shape (N_CH, N_BIN), complex
        Range‑FFT result for one frame.
    coords_xy   : ndarray, shape (N_CH, 2), float (metres)
        Antenna X‑ and Y‑coordinates in the same units.
    fc_hz       : float
        Radar centre frequency in Hz.
    bin_sel     : int, slice or 1‑D index array
        Which range bin(s) to use.  If multiple bins are given they are averaged.
    az_grid_deg : 1‑D arraylike
        Azimuth grid (deg) – horizontal scan.
    el_grid_deg : 1‑D arraylike
        Elevation grid (deg) – vertical scan.

    Returns
    -------
    P           : ndarray, shape (len(el_grid_deg), len(az_grid_deg))
        Beam‑power for each (el, az) cell.
    az_grid_deg : 1‑D np.ndarray (returned for convenience)
    el_grid_deg : 1‑D np.ndarray
    """
    c   = 299_792_458.0
    lam = c / fc_hz
    k   = 2*np.pi / lam

    # ---- 1) snapshot for the desired range bin(s) ---------------------------
    snap = range_fft[:, bin_sel]
    if snap.ndim == 2:                      # user asked for several bins
        snap = snap.mean(axis=1)            # coherent integration
    # shape (N_CH,)

    # ---- 2) build angle grids ----------------------------------------------
    AZ, EL = np.deg2rad(np.meshgrid(az_grid_deg, el_grid_deg,
                                    indexing='xy'))  # AZ: (Nel, Naz)

    # ---- 3) steering matrix for *sparse* array ------------------------------
    X, Y = coords_xy.T                      # both (N_CH,)
    phase = k * (X[:, None, None] * np.cos(EL) * np.sin(AZ) +
                 Y[:, None, None] * np.sin(EL))
    A = np.exp(-1j * phase)                 # (N_CH, Nel, Naz)

    # ---- 4) classical (Bartlett) power --------------------------------------
    # tensordot → (Nel, Naz).  Equivalent to Σ_i conj(A_i)·snap_i
    P = np.abs(np.tensordot(np.conj(A), snap, axes=([0], [0])))**2
    return P, az_grid_deg, el_grid_deg


def get_ant_space_map():
    """
    Get the antenna space map for the given frequency.
    The space map is defined as the right and down space for each antenna.
    """
    # right and down space map for each antenna
    ant_space_map = np.zeros((16, 2))
    for ant_idx in range(4):
        ant_space_map[ant_idx, 0] = (4-ant_idx)
        ant_space_map[ant_idx+4, 0] = (4-ant_idx)+4
        ant_space_map[ant_idx+8, 0] = (4-ant_idx)+4
        ant_space_map[ant_idx+4, 1] = 2
        ant_space_map[ant_idx+8, 1] = 1
        ant_space_map[ant_idx+12, 0] = (4-ant_idx)+4
        ant_space_map[ant_idx+12, 1] = 0
    
    ant_space_map -= 4.5
    ant_space_map *= 2.5e-3  # Convert to meters
    return ant_space_map

def calculate_range_fft(frame):
    data3d = frame.reshape((4, 4, 64))
    data3d = data3d - np.mean(data3d, axis=-1, keepdims=True)  # Remove DC offset
    # apply a hanning window to the ADC data
    data3d = data3d * np.hanning(64)[np.newaxis, np.newaxis, :]
    fft64 = np.fft.fft(data3d, axis=-1, n=64 * 4)
    range_fft = fft64[:, :, :64]
    return range_fft

def get_2D_feature_map_amp(range_fft, range_bins=np.arange(20, 22, 1), range_azimuth=False):
    ant_space_map = get_ant_space_map()
    if not range_azimuth:
        P, az, el = az_el_beammap(range_fft.reshape(16, 64), ant_space_map, fc_hz=60e9, bin_sel=range_bins)
    else:
        raise NotImplementedError("Range azimuth beamforming is not implemented yet.")
    return np.flip(P, 0)

def image_to_world(H, W, h,
                   d_top, d_bottom,
                   d_left, d_right):
    """
    Compute world (x,y,0) coords for each pixel in an H×W image,
    given camera height h and slant distances to center of each edge.
    Assuming the camera is at (0, 0, h) and looking down at the plane z=0.
    
    Returns X, Y, Z arrays of shape (H, W).
    """
    # 1) compute half‐spans on the plane
    y_top    = np.sqrt(max(d_top**2    - h**2, 0.0))
    y_bottom = np.sqrt(max(d_bottom**2 - h**2, 0.0))
    x_left   = np.sqrt(max(d_left**2   - h**2, 0.0))
    x_right  = np.sqrt(max(d_right**2  - h**2, 0.0))

    # 2) set extents
    Xmin, Xmax = -x_left,  x_right
    Ymin, Ymax = y_top, y_bottom


    # 3) normalized grids
    jj = np.linspace(0, 1, W)
    ii = np.linspace(0, 1, H)
    U, V = np.meshgrid(jj, ii)

    # 4) map to world
    X = Xmin + U * (Xmax - Xmin)
    Y = Ymin + V * (Ymax - Ymin)
    Z = np.zeros_like(X)

    return X, Y, Z


def pixel_angles_and_range(X, Y, Z, a, b, h, degrees=False):
    """
    Given pixel-world coordinates X,Y,Z (each H×W),
    and a module at (a, b, h),
    compute per-pixel:
      - R: slant range
      - az: azimuth angle (atan2(dy, dx))
      - el: elevation angle (atan2(dz, sqrt(dx^2+dy^2)))
    If degrees=True, angles are returned in degrees.
    """
    # vector from module to each pixel
    dx = X - a
    dy = Y - b
    dz = Z - h  # typically Z=0, so dz = -h

    # range
    R  = np.sqrt(dx**2 + dy**2 + dz**2)

    # azimuth
    az = -np.arctan2(dx, -dz)

    # elevation
    # horizontal_dist = np.sqrt(dx**2 + dy**2)
    el = np.arctan2(dy, -dz)

    if degrees:
        az = np.degrees(az)
        el = np.degrees(el)

    return R, az, el

def from_mask_to_angle(mask):
    """
    Given a binary mask of shape (H, W)
    use the predefined distances and height value to compute the angles seen from the RADAR
    """
    try:
        az_and_el = np.load("./featureMapCreator/az_and_el.npy")
        az = az_and_el[0, :]
        el = az_and_el[1, :]
        assert az.shape == mask.shape and el.shape == mask.shape, "Loaded azimuth and elevation angles do not match the mask shape."
    except FileNotFoundError:
        H, W = mask.shape
        h = 0.91  # camera height in meters
        d_top, d_bottom = 0.96, 0.89
        d_left, d_right = 1.01, 0.965
        X, Y, Z = image_to_world(H, W, h, d_top, d_bottom, d_left, d_right)
        radar_x = -0.035  # RADAR x position in meters
        radar_y = 0.105  # RADAR y position in meters
        R, az, el = pixel_angles_and_range(X, Y, Z, radar_x, radar_y, h-0.01, degrees=True)
        # plt.figure(figsize=(12, 4))
        # plt.subplot(1, 3, 1)
        # plt.imshow(R, cmap='viridis')
        # plt.title('Slant Range')
        # plt.colorbar(label='Range (m)')
        # plt.subplot(1, 3, 2)
        # plt.imshow(az, cmap='viridis')
        # plt.title('Azimuth Angle')
        # plt.colorbar(label='Azimuth (degrees)')
        # plt.subplot(1, 3, 3)
        # plt.imshow(el, cmap='viridis')
        # plt.title('Elevation Angle')
        # plt.colorbar(label='Elevation (degrees)')
        # plt.tight_layout()
        # plt.savefig("output.png")
        # # Apply the mask to the angles
        # az[~mask] = 0
        # el[~mask] = 0
        az_and_el = np.array([az, el])
        np.save("./featureMapCreator/az_and_el.npy", az_and_el)
        print("Saved azimuth and elevation angles to disk.")
    return az, el


def synthesize_radar_feature_map_fast(mask, radar_feature_map, min_value=0):
    """
    A fully vectorized version of synthesize_radar_feature_map:
      - Eliminates Python loops by direct index computation
      - Uses NumPy rint and clipping to map angles to bins
    """
    try:
        idx_az_and_el = np.load("./featureMapCreator/idx_az_and_el.npy")
        idx_az = idx_az_and_el[0, :]
        idx_el = idx_az_and_el[1, :]
        assert idx_az.shape == mask.shape and idx_el.shape == mask.shape, "Loaded indices do not match the mask shape."
    except FileNotFoundError:
        # Compute az/el angles once
        az, el = from_mask_to_angle(mask)
        # Number of bins and angle step
        N = radar_feature_map.shape[0]
        # Vectorized index computation
        idx_az = np.clip(np.rint((az + 30)).astype(int), 0, N - 1)
        idx_el = np.clip(np.rint((el + 30)).astype(int), 0, N - 1)
        idx_az_and_el = np.array([idx_az, idx_el])
        np.save("./featureMapCreator/idx_az_and_el.npy", idx_az_and_el)

    # # Build feature map in one shot
    feat_map = np.full(mask.shape, min_value, dtype=radar_feature_map.dtype)
    feat_map[mask] = radar_feature_map[idx_el[mask], idx_az[mask]]
    return feat_map



def overlay_masks_on_frame(frame: np.ndarray, masks: torch.Tensor, color=(0, 0, 255), threshold=0.5) -> np.ndarray:
    """
    Overlay predicted masks onto the frame.

    Args:
        frame: BGR image array of shape (H, W, 3).
        masks: Tensor of shape (N, 1, Hm, Wm) containing raw mask logits or values.
        color: BGR color tuple for mask overlay.
        threshold: Float threshold to binarize masks.

    Returns:
        The frame with masks overlaid.
    """
    # Resize masks to frame size
    masks_resized = F.interpolate(masks.to(torch.float32),
                                  size=(frame.shape[0], frame.shape[1]),
                                  mode="bilinear",
                                  align_corners=False)
    # Binarize
    masks_bin = (masks_resized > threshold).cpu().numpy()  # shape: (N,1,H,W)
    # Overlay
    for i in range(masks_bin.shape[0]):
        obj_mask = masks_bin[i, 0]
        frame[obj_mask] = color
    return frame, masks_bin


def overlay_radar_amplitude_on_frame(frame: np.ndarray, feat_map: np.ndarray, mask: np.ndarray, max_val: float = 2e9) -> np.ndarray:
    h, w = frame.shape[:2]
    if feat_map.shape[:2] != (h, w):
        feat_map = cv2.resize(feat_map, (w, h), interpolation=cv2.INTER_LINEAR)

    # fast exits
    if mask.dtype != np.uint8:
        mask_u8 = (mask.astype(np.uint8)) * 255
    else:
        mask_u8 = mask
    if not mask_u8.any():
        return frame
    if np.all(mask_u8 == 255):
        full_mask = True
    else:
        full_mask = False

    # clip + normalize in-place
    lo, hi = 1.5e4, max_val
    feat = feat_map.astype(np.float32, copy=False)
    np.clip(feat, lo, hi, out=feat)
    cv2.subtract(feat, lo, feat)                       # (x - lo)
    cv2.multiply(feat, 255.0 / (hi - lo), feat)        # scale to [0,255]
    heat8 = feat.astype(np.uint8)

    # colormap
    heat_color = cv2.applyColorMap(heat8, cv2.COLORMAP_VIRIDIS)

    # compose (one pass)
    if full_mask:
        return heat_color
    out = frame.copy()
    cv2.copyTo(heat_color, mask_u8, out)
    return out

def overlay_acoustic_feature_on_frame(frame: np.ndarray, feat_map: np.ndarray, mask: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    if feat_map.shape[:2] != (h, w):
        feat_map = cv2.resize(feat_map, (w, h), interpolation=cv2.INTER_LINEAR)

    # fast exits
    if mask.dtype != np.uint8:
        mask_u8 = (mask.astype(np.uint8)) * 255
    else:
        mask_u8 = mask
    if not mask_u8.any():
        return frame
    if np.all(mask_u8 == 255):
        full_mask = True
    else:
        full_mask = False

    # compose (one pass)
    if full_mask:
        return feat_map
    out = frame.copy()
    cv2.copyTo(feat_map, mask_u8, out)
    return out


def rotate_and_crop_image(img, angle=-1.2, x0_rel=0.06, x1_rel=0.75, y0_rel=0.11, y1_rel=0.56):
    # Check if input is numpy array
    if isinstance(img, np.ndarray):
        # Convert numpy array to PIL Image
        if img.ndim == 2:  # Grayscale
            pil_img = Image.fromarray(img, mode='L')
        elif img.ndim == 3 and img.shape[2] == 3:  # RGB
            pil_img = Image.fromarray(img, mode='RGB')
        elif img.ndim == 3 and img.shape[2] == 4:  # RGBA
            pil_img = Image.fromarray(img, mode='RGBA')
        else:
            raise ValueError(f"Unsupported array shape: {img.shape}")
        
        # Process with PIL
        rotated = pil_img.rotate(angle, expand=True)
        W, H = rotated.size
        left   = int(x0_rel * W)
        upper  = int(y0_rel * H)
        right  = int(x1_rel * W)
        lower  = int(y1_rel * H)
        cropped = rotated.crop((left, upper, right, lower))
        
        # Convert back to numpy array
        return np.array(cropped.convert("RGB"))
    else:
        # Original PIL Image processing
        rotated = img.rotate(angle, expand=True)
        W, H = rotated.size
        left   = int(x0_rel * W)
        upper  = int(y0_rel * H)
        right  = int(x1_rel * W)
        lower  = int(y1_rel * H)
        cropped = rotated.crop((left, upper, right, lower))
        return cropped

def rotate_and_crop_cv2(img, *,
                        angle=0.0,
                        x0_rel=0.06, x1_rel=0.75,
                        y0_rel=0.11, y1_rel=0.56):
    """Rotate (if angle != 0) and crop an image.
       Returns in the same format (PIL or NumPy BGR) it received.
    """
    # ── normalise to NumPy/BGR ───────────────────────────────────────────────
    pil_in = isinstance(img, Image.Image)
    if pil_in:
        img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    h, w = img.shape[:2]

    # ── fast-path: skip rotation when angle is zero-ish ─────────────────────
    if abs(angle) > 1e-3:
        # rotation matrix about the centre
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)

        # expand canvas so nothing gets clipped (PIL’s expand=True behaviour)
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)

        # shift the image to the new centre
        M[0, 2] += (new_w / 2) - w / 2
        M[1, 2] += (new_h / 2) - h / 2

        img = cv2.warpAffine(img, M, (new_w, new_h), flags=cv2.INTER_LINEAR)
        h, w = img.shape[:2]

    # ── crop ────────────────────────────────────────────────────────────────
    x0, x1 = int(x0_rel * w), int(x1_rel * w)
    y0, y1 = int(y0_rel * h), int(y1_rel * h)
    img = img[y0:y1, x0:x1]

    # ── convert back if needed ──────────────────────────────────────────────
    if pil_in:
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    return img


def main():
    parser = argparse.ArgumentParser(
        description="Track object in folder of images using SAM and save masked outputs."
    )
    parser.add_argument(
        "--input_dir", default='/home/${PC_USER}/.cache/huggingface/lerobot/${HF_USER}/testmmWave/images/observation.images.top/episode_000003/',
        help="Directory containing input image frames"          
    )
    parser.add_argument(
        "--output_dir", 
        default='/home/${PC_USER}/.cache/huggingface/lerobot/${HF_USER}/testmmWave/images/mask_output',
        help="Directory where masked frames will be saved"
    )
    parser.add_argument(
        "--sam_config", default='configs/sam2.1/sam2.1_hiera_s.yaml',
        help="Path to SAM configuration YAML file"
    )
    parser.add_argument(
        "--sam_ckpt", default='./Grounded-SAM-2/checkpoints/sam2.1_hiera_small.pt',
        help="Path to SAM checkpoint file"
    )
    parser.add_argument(
        "--device", default="cuda",
        help="Torch device to run inference on (e.g., cuda:0 or cpu)"
    )
    parser.add_argument(
        "--bbox", type=int, nargs=4,
        metavar=("X", "Y", "W", "H"),
        help="Initial bounding box for the object (x, y, w, h)."
    )
    args = parser.parse_args()

    # Ensure output directory exists
    os.makedirs(args.output_dir, exist_ok=True)

    # # Build the SAM2 object tracker (single object)
    # sam = build_sam2_object_tracker(
    #     num_objects=1,
    #     config_file=args.sam_config,
    #     ckpt_path=args.sam_ckpt,
    #     device=args.device,
    #     verbose=False
    # )
    sam2_all_mask = build_sam2(args.sam_config, args.sam_ckpt, device=args.device, apply_postprocessing=False)
    mask_generator = SAM2AutomaticMaskGenerator(sam2_all_mask, min_mask_region_area=200.0, pred_iou_thresh=0.7)

    # Verify which GPU is being used
    if torch.cuda.is_available():
        print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'Not set')}")
        print(f"Number of visible GPUs: {torch.cuda.device_count()}")
        print(f"Current device: {torch.cuda.current_device()}")
        print(f"Device name: {torch.cuda.get_device_name(torch.cuda.current_device())}")

    # Gather and sort image files
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    frame_files = sorted([
        f for f in os.listdir(args.input_dir)
        if os.path.splitext(f.lower())[1] in valid_exts
    ])
    if not frame_files:
        raise RuntimeError(f"No image files found in {args.input_dir}")
    
    ref_raw_data = np.load('/home/${PC_USER}/.cache/huggingface/lerobot/${HF_USER}/testmmWave/radar_ref_episode_1.npy')
    range_bins = np.arange(18, 23, 1)
    radar_moving_wnd_idx = 0
    radar_wnd_size = 5
    radar_window_data = np.zeros((radar_wnd_size, 4, 4, 64), dtype=np.complex128)

    masks= None
    # Inference loop
    with torch.inference_mode():
        for idx, fname in enumerate(frame_files[60:]):
            frame_path = os.path.join(args.input_dir, fname)
            frame = Image.open(frame_path)
            frame = rotate_and_crop_image(frame, angle=0, x0_rel=0.18, x1_rel=0.77, y0_rel=0.07, y1_rel=0.85)
            frame = np.array(frame.convert("RGB"))

            if frame is None:
                print(f"Warning: failed to read {frame_path}, skipping.")
                continue
            
            if masks is None:
                # image = Image.open(frame_path)
                # image_seg = rotate_and_crop_image(image, angle=0, x0_rel=0.20, x1_rel=0.73, y0_rel=0.08, y1_rel=0.55)
                # image_seg = np.array(image_seg.convert("RGB"))
                # image_bg = rotate_and_crop_image(image, angle=0, x0_rel=0.18, x1_rel=0.77, y0_rel=0.07, y1_rel=0.85)
                # image_bg = np.array(image_bg.convert("RGB"))
                # print(f"Processing image: {fname}, size: {image_seg.size}")
                # track_masks = np.zeros((image_seg.shape[0], image_seg.shape[1]), dtype=bool)
                # print(f'track_masks shape: {track_masks.shape}')
                # masks = mask_generator.generate(image_seg)
                # # sort the masks by area in descending order
                # masks = sorted(masks, key=lambda x: x['bbox'][1], reverse=False) # sorted by y coordinate of bbox
                # print(f"Number of masks generated: {len(masks)}")
                # for i in range(len(masks)):
                #     print(f'all keys in mask {i}: {masks[i].keys()}')
                #     print(f'mask{i} segmentation: {masks[i].get("segmentation", None).shape}')
                #     print(f"Mask {i}: area={masks[i]['area']}, bbox={masks[i]['bbox']}, stability_score={masks[i]['stability_score']}")
                # for mask in masks:
                #     if mask['area'] > 5000 and mask['bbox'][1] < 400 and mask['bbox'][2] < 500: # some thresholding to filter out small masks
                #         segments = mask.get("segmentation", None)
                #         track_masks = np.logical_or(track_masks, segments)
                # W, H = image.size
                # x0_s, y0_s = 0.20, 0.08
                # x0_b, y0_b = 0.18, 0.07
                # # compute pixel‐offsets
                # off_x = int((x0_s - x0_b) * W)
                # off_y = int((y0_s - y0_b) * H)

                # mh, mw = track_masks.shape[:2]
                # bh, bw = image_bg.shape[:2]

                # # make empty mask
                # mask_bg = np.zeros((bh, bw), dtype=track_masks.dtype)
                # mask_bg[off_y:off_y+mh, off_x:off_x+mw] = track_masks # paste the smaller mask onto the background mask
                # track_masks = mask_bg
                # np.save('./track_masks_for_test.npy', track_masks)


                bgr = cv2.imread(frame_path, cv2.IMREAD_COLOR)
                seg_bgr = rotate_and_crop_cv2(bgr, angle=0, x0_rel=0.20, x1_rel=0.73, y0_rel=0.08, y1_rel=0.55)
                bg_bgr  = rotate_and_crop_cv2(bgr, angle=0, x0_rel=0.18, x1_rel=0.77, y0_rel=0.07, y1_rel=0.85)

                # offsets computed from the ORIGINAL full image size (cv2 is HxW)
                H_full, W_full = bgr.shape[:2]
                x0_s, y0_s = 0.20, 0.08
                x0_b, y0_b = 0.18, 0.07
                off_x = int((x0_s - x0_b) * W_full)
                off_y = int((y0_s - y0_b) * H_full)

                mh, mw = seg_bgr.shape[:2]
                bh, bw = bg_bgr.shape[:2]

                # SAM2 generator expect RGB
                seg_rgb = cv2.cvtColor(seg_bgr, cv2.COLOR_BGR2RGB)

                print(f"Processing image: {fname}, size: {seg_rgb.shape[1]}x{seg_rgb.shape[0]}")
                track_masks = np.zeros(seg_rgb.shape[:2], dtype=bool)
                print(f"track_masks shape: {track_masks.shape}")

                masks = mask_generator.generate(seg_rgb)
                masks = sorted(masks, key=lambda x: x['bbox'][1])  # sort by y

                print(f"Number of masks generated: {len(masks)}")
                for i, m in enumerate(masks):
                    seg = m.get("segmentation", None)
                    print(f"all keys in mask {i}: {list(m.keys())}")
                    print(f"mask{i} segmentation: {None if seg is None else seg.shape}")
                    print(f"Mask {i}: area={m['area']}, bbox={m['bbox']}, stability_score={m['stability_score']}")

                for m in masks:
                    if m['area'] > 5000 and m['bbox'][1] < 400 and m['bbox'][2] < 500:
                        seg = m.get("segmentation", None)
                        if seg is not None:
                            track_masks |= seg.astype(bool)

                # paste with clipping
                mask_bg = np.zeros((bh, bw), dtype=bool)
                y0 = max(0, off_y); x0 = max(0, off_x)
                y1 = min(bh, off_y + mh); x1 = min(bw, off_x + mw)
                sy0 = max(0, -off_y); sx0 = max(0, -off_x)
                if (y1 > y0) and (x1 > x0):
                    mask_bg[y0:y1, x0:x1] = track_masks[sy0:sy0+(y1-y0), sx0:sx0+(x1-x0)]
                # np.save('./track_masks_for_test_2.npy', mask_bg)
                # exit()
                # track_masks = np.load('./track_masks.npy')
            # # Convert BGR to RGB for SAM
            # img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # if idx == 0:
            #     # Determine initial bounding box and convert to [x1,y1,x2,y2]
            #     if args.bbox:
            #         x, y, w, h = args.bbox
            #     else:
            #         x, y, w, h = masks[1]['bbox'] # smallest y-coordinate mask except the first one
            #     x2, y2 = x + w, y + h
            #     # Create tensor of shape (1,4) with pixel coords
            #     bbox = np.array([[[x, y], [x2, y2]]])
            #     sam_out = sam.track_new_object(img=img_rgb, box=bbox)
            # else:
            #     sam_out = sam.track_all_objects(img=img_rgb)

            # masks = sam_out.get("pred_masks")
            # print(f"Frame {idx+1}/{len(frame_files)}: Found {len(masks)} masks")
            # # Overlay masks
            # masked_frame, mask_bins = overlay_masks_on_frame(frame.copy(), masks)
            # print(mask_bins.shape)
            # print(mask_bins[0, 0, 100, 0:10])

            # get radar raw beamforming results
            radar_path = args.input_dir.replace('.top', '.radar').replace('_processed', '')
            radar_fname = fname.split('.')[0] + '.npy'
            radar_data = np.load(os.path.join(radar_path, radar_fname))
            radar_window_data[radar_moving_wnd_idx] = (radar_data)
            radar_moving_wnd_idx = (radar_moving_wnd_idx + 1) % radar_wnd_size
            radar_window_data_mean = np.mean(radar_window_data, axis=0)
            radar_window_data_mean -= ref_raw_data
            radar_feature_map = get_2D_feature_map_amp(calculate_range_fft(radar_window_data_mean), range_bins=range_bins)

            # apply color map to radar_feature_map and use matplotlib to visualize
            radar_feature_map = np.clip(radar_feature_map, 15e3, 2e9)
            # Normalize for visualization
            radar_feature_map_norm = (radar_feature_map - 15e3) / (2e9 - 15e3)

            # Create figure and plot
            plt.figure(figsize=(8, 8))
            plt.imshow(radar_feature_map_norm, cmap='viridis', aspect='equal')
            plt.colorbar(label='Normalized Amplitude')
            plt.title(f'Radar Feature Map - Frame {idx+1}')
            plt.xlabel('Azimuth (degrees)')
            plt.ylabel('Elevation (degrees)')

            # Add axis labels with actual angle values
            n_ticks = 7
            tick_positions = np.linspace(0, radar_feature_map.shape[0]-1, n_ticks)
            tick_labels = np.linspace(-30, 30, n_ticks).astype(int)
            plt.xticks(tick_positions, tick_labels)
            plt.yticks(tick_positions, tick_labels)

            # Save the matplotlib figure
            plt_save_path = os.path.join(args.output_dir, radar_fname.replace('.npy', '_radar_heatmap.png'))
            plt.savefig(plt_save_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"Radar heatmap saved to {plt_save_path}")
            
            feat_map, az, el = synthesize_radar_feature_map_fast(track_masks, radar_feature_map, min_value=0, cmap_name='viridis')
            exit()
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            radar_overlay = overlay_radar_amplitude_on_frame(frame_bgr, feat_map, track_masks)

            # 5. save or show
            cv2.imwrite(os.path.join(args.output_dir, radar_fname.replace('.npy', '_combined.png')), radar_overlay)

            # # Create figure and plot
            # plt.figure(figsize=(8, 8))
            # plt.imshow(radar_feature_map_norm, cmap='viridis', extent=[np.min(az), np.max(az), np.min(el), np.max(el)])
            # plt.colorbar(label='Normalized Amplitude')
            # plt.title(f'Radar Feature Map - Frame {idx+1}')
            # plt.xlabel('Azimuth (degrees)')
            # plt.ylabel('Elevation (degrees)')
            # # Save the matplotlib figure
            # plt_save_path = os.path.join(args.output_dir, radar_fname.replace('.npy', '_radar_heatmap_crop.png'))
            # plt.savefig(plt_save_path, dpi=150, bbox_inches='tight')
            # plt.close()
            # print(f"Radar heatmap saved to {plt_save_path}")

            # # Save the feature map image with its original shape
            # feature_map_img_path = os.path.join(args.output_dir, radar_fname.replace('.npy', '_feature_map.png'))
            # Image.fromarray(radar_overlay).save(feature_map_img_path)
            # print(f"Feature map saved to {feature_map_img_path}")

            # # Save result
            # save_path = os.path.join(args.output_dir, fname)
            # cv2.imwrite(save_path, masked_frame)
            # print(f"[{idx+1}/{len(frame_files)}] Saved masked frame: {save_path}")


if __name__ == "__main__":
    main()
