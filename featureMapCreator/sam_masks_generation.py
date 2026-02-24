#!/usr/bin/env python3
"""
Track an object across a sequence of image frames using the SAM2 object tracker
and save masked outputs to a new directory instead of visualizing.
"""
import os
import argparse
import cv2
from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F
from sam2.build_sam import build_sam2, build_sam2_object_tracker
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator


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


def main():
    parser = argparse.ArgumentParser(
        description="Track object in folder of images using SAM and save masked outputs."
    )
    parser.add_argument(
        "--input_dir", default='/home/intern2/${PC_FOLDER}/MSRA_robotic_wireless/featureMapCreator/blueberry_drink/observation.images.top/episode_000000_processed',
        help="Directory containing input image frames"          
    )
    parser.add_argument(
        "--output_dir", 
        default='/home/intern2/${PC_FOLDER}/MSRA_robotic_wireless/featureMapCreator/blueberry_drink/observation.images.top/mask_output',
        help="Directory where masked frames will be saved"
    )
    parser.add_argument(
        "--sam_config", default='configs/sam2.1/sam2.1_hiera_l.yaml',
        help="Path to SAM configuration YAML file"
    )
    parser.add_argument(
        "--sam_ckpt", default='./checkpoints/sam2.1_hiera_large.pt',
        help="Path to SAM checkpoint file"
    )
    parser.add_argument(
        "--device", default="cuda:0",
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

    # Build the SAM2 object tracker (single object)
    sam = build_sam2_object_tracker(
        num_objects=1,
        config_file=args.sam_config,
        ckpt_path=args.sam_ckpt,
        device=args.device,
        verbose=False
    )
    sam2_all_mask = build_sam2(args.sam_config, args.sam_ckpt, device=args.device, apply_postprocessing=False)
    mask_generator = SAM2AutomaticMaskGenerator(sam2_all_mask, min_mask_region_area=200.0, pred_iou_thresh=0.7)

    # Gather and sort image files
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    frame_files = sorted([
        f for f in os.listdir(args.input_dir)
        if os.path.splitext(f.lower())[1] in valid_exts
    ])
    if not frame_files:
        raise RuntimeError(f"No image files found in {args.input_dir}")
    
    
    masks= None
    # Inference loop
    with torch.inference_mode():
        for idx, fname in enumerate(frame_files):
            frame_path = os.path.join(args.input_dir, fname)
            frame = cv2.imread(frame_path)
            if frame is None:
                print(f"Warning: failed to read {frame_path}, skipping.")
                continue
            
            if masks is None:
                image = Image.open(frame_path)
                image = np.array(image.convert("RGB"))
                masks = mask_generator.generate(image)
                # sort the masks by area in descending order
                masks = sorted(masks, key=lambda x: x['bbox'][1], reverse=False) # sorted by y coordinate of bbox
                print(f"Number of masks generated: {len(masks)}")
                for i in range(len(masks)):
                    print(f"Mask {i}: area={masks[i]['area']}, bbox={masks[i]['bbox']}, stability_score={masks[i]['stability_score']}")

            # Convert BGR to RGB for SAM
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            if idx == 0:
                # Determine initial bounding box and convert to [x1,y1,x2,y2]
                if args.bbox:
                    x, y, w, h = args.bbox
                else:
                    x, y, w, h = masks[1]['bbox'] # smallest y-coordinate mask except the first one
                x2, y2 = x + w, y + h
                # Create tensor of shape (1,4) with pixel coords
                bbox = np.array([[[x, y], [x2, y2]]])
                print(f"Initial bounding box: {bbox}")
                sam_out = sam.track_new_object(img=img_rgb, box=bbox)
            else:
                sam_out = sam.track_all_objects(img=img_rgb)

            masks = sam_out.get("pred_masks")
            print(f"Frame {idx+1}/{len(frame_files)}: Found {len(masks)} masks")
            # Overlay masks
            masked_frame, mask_bins = overlay_masks_on_frame(frame.copy(), masks)
            print(mask_bins.shape)
            print(mask_bins[0, 0, 100, 0:10])
            exit()
            # Save result
            save_path = os.path.join(args.output_dir, fname)
            cv2.imwrite(save_path, masked_frame)
            print(f"[{idx+1}/{len(frame_files)}] Saved masked frame: {save_path}")


if __name__ == "__main__":
    main()
