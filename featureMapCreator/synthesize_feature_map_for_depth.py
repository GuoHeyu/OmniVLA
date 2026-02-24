import cv2
from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import os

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

def overlay_depth_to_rgb(img_depth, img_rgb, mask, scale_factor=2.4, x_offset=95, y_offset=-18):
    """
    Reverse mode (all BGR):
    - Keep img_depth as the canvas.
    - Shrink img_rgb + mask by 1/scale_factor.
    - Show DEPTH where mask==1, RGB elsewhere (same as your original logic).
    Returns BGR image same size as img_depth.
    """

    H_r, W_r = img_rgb.shape[:2]
    H_d, W_d = img_depth.shape[:2]
    s = 1.0 / float(scale_factor)

    # 1) Resize RGB DOWN
    W_s = max(1, int(round(W_r * s)))
    H_s = max(1, int(round(H_r * s)))
    rgb_small = cv2.resize(img_rgb, (W_s, H_s), interpolation=cv2.INTER_AREA)

    # 2) Build the small mask directly (equivalent to: put mask in a full-size canvas, then downscale)
    #    We replicate the same rounding path: compute the same TOP-LEFT in full-res, then divide.
    y0_full = int(max(0, 0.07 * H_r))   # same as before
    x0_full = int(max(0, 0.18 * W_r))   # same as before
    y0_small = int(np.floor(y0_full / scale_factor))
    x0_small = int(np.floor(x0_full / scale_factor))

    # Ensure 2D binary mask then scale it down with NEAREST (keeps exact regions)
    mask2d = mask[..., 0] if mask.ndim == 3 else mask
    mask2d = (mask2d > 0).astype(np.uint8)
    Wm_s = max(1, int(round(mask2d.shape[1] * s)))
    Hm_s = max(1, int(round(mask2d.shape[0] * s)))
    mask_small_patch = cv2.resize(mask2d, (Wm_s, Hm_s), interpolation=cv2.INTER_NEAREST)

    # Place the small patch into a small full-image mask (avoids big allocation + resize)
    mask_small_full = np.zeros((H_s, W_s), dtype=np.uint8)
    h_copy = min(H_s - y0_small, mask_small_patch.shape[0])
    w_copy = min(W_s - x0_small, mask_small_patch.shape[1])
    if h_copy > 0 and w_copy > 0:
        mask_small_full[y0_small:y0_small + h_copy, x0_small:x0_small + w_copy] = mask_small_patch[:h_copy, :w_copy]
    mask_small_full = (mask_small_full * 255).astype(np.uint8)  # for cv2 bitwise ops

    # 3) Compute ROI on the depth canvas using offsets (identical clipping math as yours)
    src_h, src_w = H_s, W_s
    dst_y0 = max(0, y_offset)
    dst_x0 = max(0, x_offset)
    dst_y1 = min(H_d, y_offset + src_h)
    dst_x1 = min(W_d, x_offset + src_w)

    src_y0 = max(0, -y_offset)
    src_x0 = max(0, -x_offset)

    roi_h = dst_y1 - dst_y0
    roi_w = dst_x1 - dst_x0

    # 4) Blend: keep DEPTH where mask==1, keep RGB elsewhere (same logic as before)
    out = img_depth.copy()
    if roi_h > 0 and roi_w > 0:
        rgb_roi  = rgb_small[src_y0:src_y0 + roi_h, src_x0:src_x0 + roi_w]
        m_roi    = mask_small_full[src_y0:src_y0 + roi_h, src_x0:src_x0 + roi_w]

        inv_m = cv2.bitwise_not(m_roi)

        dst_roi = out[dst_y0:dst_y0 + roi_h, dst_x0:dst_x0 + roi_w]
        rgb_fg  = cv2.bitwise_and(rgb_roi,  rgb_roi,  mask=inv_m)   # RGB where mask==0
        dep_bg  = cv2.bitwise_and(dst_roi,  dst_roi,  mask=m_roi)   # DEPTH where mask==1
        out[dst_y0:dst_y0 + roi_h, dst_x0:dst_x0 + roi_w] = cv2.add(rgb_fg, dep_bg)


    # # Quick viz (RGB)
    # plt.figure(figsize=(4,3))
    # plt.imshow((cv2.cvtColor(out, cv2.COLOR_BGR2RGB)))
    # plt.axis('off')
    # plt.show()

    return out

def overlay_depth_or_thermal(img, rgb, mask, img_type='depth'):
    if img_type == 'depth':
        return overlay_depth_to_rgb(img, rgb, mask, scale_factor=2.4, x_offset=-103, y_offset=-33)
    elif img_type == 'thermal':
        return overlay_depth_to_rgb(img, rgb, mask, scale_factor=3.7, x_offset=-125, y_offset=-35)

# from dataclasses import dataclass

# @dataclass
# class _OverlayPlan:
#     # constants
#     H_r: int; W_r: int
#     H_d: int; W_d: int
#     s: float
#     H_s: int; W_s: int
#     Hm_s: int; Wm_s: int
#     y0_small: int; x0_small: int
#     # ROI mapping
#     dst_slice: tuple
#     src_slice: tuple
#     roi_h: int; roi_w: int
#     # reusable buffers
#     mask_small_full: np.ndarray  # (H_s, W_s) uint8

# def _make_plan(rgb_shape, depth_shape, mask_shape, scale_factor, x_offset, y_offset):
#     H_r, W_r = rgb_shape[:2]
#     H_d, W_d = depth_shape[:2]
#     s = 1.0 / float(scale_factor)
#     H_s = max(1, int(round(H_r * s)))
#     W_s = max(1, int(round(W_r * s)))

#     # original fractional crop anchors (your code)
#     y0_full = int(max(0, 0.07 * H_r))
#     x0_full = int(max(0, 0.18 * W_r))
#     y0_small = int(np.floor(y0_full / scale_factor))
#     x0_small = int(np.floor(x0_full / scale_factor))

#     # downscaled mask target size
#     Hm_s = max(1, int(round(mask_shape[0] * s)))
#     Wm_s = max(1, int(round(mask_shape[1] * s)))

#     # depth-canvas ROI from offsets
#     dst_y0 = max(0, y_offset)
#     dst_x0 = max(0, x_offset)
#     dst_y1 = min(H_d, y_offset + H_s)
#     dst_x1 = min(W_d, x_offset + W_s)

#     src_y0 = max(0, -y_offset)
#     src_x0 = max(0, -x_offset)

#     roi_h = max(0, dst_y1 - dst_y0)
#     roi_w = max(0, dst_x1 - dst_x0)

#     mask_small_full = np.zeros((H_s, W_s), dtype=np.uint8)

#     return _OverlayPlan(
#         H_r=H_r, W_r=W_r, H_d=H_d, W_d=W_d, s=s,
#         H_s=H_s, W_s=W_s, Hm_s=Hm_s, Wm_s=Wm_s,
#         y0_small=y0_small, x0_small=x0_small,
#         dst_slice=(slice(dst_y0, dst_y0 + roi_h), slice(dst_x0, dst_x0 + roi_w)),
#         src_slice=(slice(src_y0, src_y0 + roi_h), slice(src_x0, src_x0 + roi_w)),
#         roi_h=roi_h, roi_w=roi_w,
#         mask_small_full=mask_small_full,
#     )

# # tiny cache keyed by shapes + params
# _PLAN_CACHE = {}

# def overlay_depth_to_rgb(img_depth, img_rgb, mask, scale_factor=2.4, x_offset=95, y_offset=-18):
#     """
#     Reverse mode (all BGR):
#     - Keep img_depth as the canvas.
#     - Shrink img_rgb + mask by 1/scale_factor.
#     - Show DEPTH where mask==1, RGB elsewhere.
#     Returns BGR image same size as img_depth.
#     """
#     key = (
#         img_rgb.shape[:2], img_depth.shape[:2],
#         (mask.shape[0], mask.shape[1]),
#         float(scale_factor), int(x_offset), int(y_offset)
#     )
#     plan = _PLAN_CACHE.get(key)
#     if plan is None:
#         plan = _make_plan(img_rgb.shape, img_depth.shape, mask.shape, scale_factor, x_offset, y_offset)
#         _PLAN_CACHE[key] = plan

#     # 1) downscale RGB
#     rgb_small = cv2.resize(img_rgb, (plan.W_s, plan.H_s), interpolation=cv2.INTER_AREA)

#     # 2) build small mask patch (binary, nearest)
#     mask2d = mask[..., 0] if mask.ndim == 3 else mask
#     # ensure binary uint8 (0/255 for mask ops)
#     mask2d = (mask2d > 0).astype(np.uint8)
#     mask_small_patch = cv2.resize(mask2d, (plan.Wm_s, plan.Hm_s), interpolation=cv2.INTER_NEAREST)

#     # place patch into preallocated small full-image mask
#     msf = plan.mask_small_full
#     msf.fill(0)  # reuse buffer instead of re-allocating
#     h_copy = min(plan.H_s - plan.y0_small, mask_small_patch.shape[0])
#     w_copy = min(plan.W_s - plan.x0_small, mask_small_patch.shape[1])
#     if h_copy > 0 and w_copy > 0:
#         msf[plan.y0_small:plan.y0_small + h_copy, plan.x0_small:plan.x0_small + w_copy] = \
#             mask_small_patch[:h_copy, :w_copy]
#     m_roi = msf[plan.src_slice]  # view

#     # 3) blend using single copyTo (faster, fewer temporaries)
#     out = img_depth.copy()
#     if plan.roi_h > 0 and plan.roi_w > 0:
#         dst_roi = out[plan.dst_slice]                  # output ROI (write target)
#         rgb_roi = rgb_small[plan.src_slice]            # resized RGB ROI
#         depth_roi_orig = img_depth[plan.dst_slice]     # original depth ROI

#         # start from RGB, then copy depth where mask==1
#         dst_roi[:] = rgb_roi
#         cv2.copyTo(depth_roi_orig, m_roi, dst_roi)     # in-place into out's ROI

#     return out

# def overlay_depth_or_thermal(img, rgb, mask, img_type='depth'):
#     if img_type == 'depth':
#         return overlay_depth_to_rgb(img, rgb, mask, scale_factor=2.4, x_offset=-103, y_offset=-33)
#     elif img_type == 'thermal':
#         return overlay_depth_to_rgb(img, rgb, mask, scale_factor=3.7, x_offset=-125, y_offset=-35)