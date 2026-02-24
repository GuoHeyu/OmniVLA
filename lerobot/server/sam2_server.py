# server.py
from flask import Flask, request, send_file, jsonify
from sam2.build_sam import build_sam2, build_sam2_object_tracker
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
import torch, io
from PIL import Image
import numpy as np

app = Flask(__name__)
sam_config = 'configs/sam2.1/sam2.1_hiera_t.yaml'
sam_ckpt = './Grounded-SAM-2/checkpoints/sam2.1_hiera_tiny.pt'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sam2_all_mask = build_sam2(sam_config, sam_ckpt, device=device, apply_postprocessing=False)
mask_generator = SAM2AutomaticMaskGenerator(sam2_all_mask, min_mask_region_area=200.0, pred_iou_thresh=0.7)

@app.route("/segment", methods=["POST"])
def segment():
    f = request.files.get("image")
    if not f:
        return jsonify({"error": "no image"}), 400

    img = np.array(Image.open(f.stream).convert("RGB"))
    masks = mask_generator.generate(img)
    masks = sorted(masks, key=lambda x: x['bbox'][1], reverse=False) # sorted by y coordinate of bbox
    print(f"Number of masks generated: {len(masks)}")
    for i in range(len(masks)):
        print(f'all keys in mask {i}: {masks[i].keys()}')
        print(f'mask{i} segmentation: {masks[i].get("segmentation", None).shape}')
        print(f"Mask {i}: area={masks[i]['area']}, bbox={masks[i]['bbox']}, stability_score={masks[i]['stability_score']}")
    print('=======================================')
    track_masks = np.zeros((img.shape[0], img.shape[1]), dtype=bool)
    scale = 0.2
    for mask in masks:
        if mask['area'] > int(5000 * scale * scale) and mask['bbox'][1] < int(400 * scale) and mask['bbox'][1] > int(50 * scale): # some thresholding to filter out small masks
            segments = mask.get("segmentation", None)
            track_masks = np.logical_or(track_masks, segments)
    # return this track_masks to the client
    buf = io.BytesIO()
    np.save(buf, track_masks)
    buf.seek(0)
    return send_file(buf, mimetype="application/octet-stream")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
