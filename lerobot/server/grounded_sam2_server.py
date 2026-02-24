# server.py: python -m uvicorn grounded_sam2_server:app --host 0.0.0.0 --port 8000
import base64
import io
import os
import uuid
import asyncio
from typing import Dict, Optional

import numpy as np
from PIL import Image
import cv2
import torch
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel


from grounded_sam2_tracking_camera_with_continuous_id import GroundingDinoPredictor, SAM2ImageSegmentor, IncrementalObjectTracker 
from utils.mask_dictionary_model import MaskDictionaryModel  # noqa: F401
from sam2.build_sam import build_sam2_video_predictor  # noqa: F401

app = FastAPI(title="GroundedDINO+SAM2 Tracker API")

class StartSessionRequest(BaseModel):
    prompt_text: str = "person."
    detection_interval: int = 20
    grounding_model_id: str = "IDEA-Research/grounding-dino-tiny"
    sam2_model_cfg: str = "configs/sam2.1/sam2.1_hiera_l.yaml"
    sam2_ckpt_path: str = "./checkpoints/sam2.1_hiera_large.pt"
    device: str = "cuda"  # or "cpu"
    max_frames: int = 0   # optional; 0 = unlimited

class FrameResponse(BaseModel):
    session_id: str
    frame_index: int
    mask_png_base64: Optional[str] = None
    metadata_json: Optional[dict] = None
    width: int
    height: int

class EndSessionRequest(BaseModel):
    session_id: str

# In-memory session store
class Session:
    def __init__(self, session_id: str, tracker: "IncrementalObjectTracker", max_frames: int):
        self.id = session_id
        self.tracker = tracker
        self.lock = asyncio.Lock()          # ensure per-session sequential processing
        self.frame_idx = 0
        self.max_frames = max_frames

sessions: Dict[str, Session] = {}

def _png_encode_instance_mask(mask_uint16: np.ndarray) -> bytes:
    """
    Encode a uint16 instance-ID mask as lossless PNG.
    (cv2 can save 16-bit PNGs; PIL saves 8-bit by default.)
    """
    # OpenCV expects uint16 for 16-bit PNG
    if mask_uint16.dtype != np.uint16:
        mask_uint16 = mask_uint16.astype(np.uint16)
    success, buf = cv2.imencode(".png", mask_uint16)
    if not success:
        raise ValueError("PNG encoding failed for mask.")
    return buf.tobytes()

@app.post("/start", response_model=FrameResponse)
async def start_session(body: StartSessionRequest):
    session_id = str(uuid.uuid4())

    try:
        tracker = IncrementalObjectTracker(
            grounding_model_id=body.grounding_model_id,
            sam2_model_cfg=body.sam2_model_cfg,
            sam2_ckpt_path=body.sam2_ckpt_path,
            device=body.device,
            prompt_text=body.prompt_text,
            detection_interval=body.detection_interval,
        )
        # Force prompt and reset state like your script does
        tracker.set_prompt(body.prompt_text)
        sessions[session_id] = Session(session_id, tracker, body.max_frames)
        # Nothing to return yet (no frame processed), but return dimensions as 0
        return FrameResponse(
            session_id=session_id, frame_index=0, width=0, height=0,
            mask_png_base64=None, metadata_json=None
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to start session: {e}")

@app.post("/frame", response_model=FrameResponse)
async def push_frame(
    session_id: str = Form(...),
    image: UploadFile = File(...),
    return_metadata: bool = Form(False),
    return_mask: bool = Form(True),
):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Invalid session_id.")

    session = sessions[session_id]
    async with session.lock:
        if session.max_frames and session.frame_idx >= session.max_frames:
            raise HTTPException(status_code=400, detail="Max frames reached for this session.")

        # Read image bytes -> PIL -> RGB np.ndarray
        data = await image.read()
        try:
            pil = Image.open(io.BytesIO(data)).convert("RGB")
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid image.")
        image_np = np.array(pil)  # H, W, 3 RGB

        # Run the tracker
        processed = session.tracker.add_image(image_np)  # returns annotated image or None
        H, W = image_np.shape[:2]

        # Build the instance-ID mask from tracker.last_mask_dict (like save_current_state)
        frame_masks = session.tracker.last_mask_dict
        mask_img = torch.zeros(frame_masks.mask_height, frame_masks.mask_width)
        for obj_id, obj_info in frame_masks.labels.items():
            mask_img[obj_info.mask == True] = obj_id
        mask_uint16 = mask_img.numpy().astype(np.uint16)

        mask_png_b64 = None
        if return_mask:
            mask_bytes = _png_encode_instance_mask(mask_uint16)
            mask_png_b64 = base64.b64encode(mask_bytes).decode("ascii")

        meta = frame_masks.to_dict() if return_metadata else None

        session.frame_idx += 1
        return FrameResponse(
            session_id=session_id,
            frame_index=session.frame_idx,
            mask_png_base64=mask_png_b64,
            metadata_json=meta,
            width=W, height=H
        )

@app.post("/end")
async def end_session(body: EndSessionRequest):
    sess = sessions.pop(body.session_id, None)
    if not sess:
        raise HTTPException(status_code=404, detail="Invalid session_id.")
    return {"ok": True, "session_id": body.session_id}
