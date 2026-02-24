import os
# if using Apple MPS, fall back to CPU for unsupported ops
import numpy as np
import torch
import re
import matplotlib.pyplot as plt
from PIL import Image
from torchvision.ops import nms
from sam2.build_sam import build_sam2, build_sam2_video_predictor
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

np.random.seed(3)


def show_anns(anns, borders=True):
    if len(anns) == 0:
        return
    sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)
    ax = plt.gca()
    ax.set_autoscale_on(False)

    img = np.ones((sorted_anns[0]['segmentation'].shape[0], sorted_anns[0]['segmentation'].shape[1], 4))
    img[:, :, 3] = 0
    for ann in sorted_anns:
        m = ann['segmentation']
        color_mask = np.concatenate([np.random.random(3), [0.5]])
        img[m] = color_mask 
        if borders:
            import cv2
            contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE) 
            # Try to smooth contours
            contours = [cv2.approxPolyDP(contour, epsilon=0.01, closed=True) for contour in contours]
            cv2.drawContours(img, contours, -1, (0, 0, 1, 0.4), thickness=1) 

    ax.imshow(img)


def show_points(coords, labels, ax, marker_size=200):
    pos_points = coords[labels==1]
    neg_points = coords[labels==0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)


def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='green', facecolor=(0, 0, 0, 0), lw=2))


if __name__ == "__main__":
    # select the device for computation
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    
    # `video_dir` a directory of JPEG frames with filenames like `<frame_index>.jpg`
    video_dir = "/home/intern2/${PC_FOLDER}/MSRA_robotic_wireless/featureMapCreator/blueberry_drink/observation.images.top/episode_000000_processed"
    # scan all the JPEG frame names in this directory
    frame_names = [
        p for p in os.listdir(video_dir)
        if os.path.splitext(p)[-1] in [".jpg", ".jpeg", ".JPG", ".JPEG"]
    ]
    frame_names.sort(key=lambda p: int(re.search(r'\d+', os.path.splitext(p)[0]).group()))

    # first video frame: run SAM to segement all masks
    frame_idx = 60
    image = Image.open(os.path.join(video_dir, frame_names[frame_idx]))
    image = np.array(image.convert("RGB"))

    sam2_checkpoint = "./checkpoints/sam2.1_hiera_large.pt"
    model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
    sam2_all_mask = build_sam2(model_cfg, sam2_checkpoint, device="cuda:0", apply_postprocessing=False)
    video_predictor = build_sam2_video_predictor(model_cfg, sam2_checkpoint, device=device)

    mask_generator = SAM2AutomaticMaskGenerator(sam2_all_mask, min_mask_region_area=200.0, pred_iou_thresh=0.7)
    masks = mask_generator.generate(image)
    # sort the masks by area in descending order
    masks = sorted(masks, key=lambda x: x['area'], reverse=True)
    
    print(f"Number of masks generated: {len(masks)}")
    for i in range(len(masks)):
        print(f"Mask {i}: area={masks[i]['area']}, bbox={masks[i]['bbox']}, stability_score={masks[i]['stability_score']}")

    plt.figure(figsize=(5, 5))
    plt.imshow(image)
    show_anns(masks)
    plt.axis('off')
    # plt.show() 
    plt.savefig('../MSRA_robotic_wireless/featureMapCreator/sam2_all_mask_output.png', bbox_inches='tight', pad_inches=0)