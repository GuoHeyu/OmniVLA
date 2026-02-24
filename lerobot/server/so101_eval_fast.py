import lightning as L
import numpy as np
import torch
import sys

from safetensors.torch import load_file
from lerobot.common.datasets.lerobot_dataset import MultiLeRobotDataset
from lerobot.common.policies.factory import make_policy
from lerobot.common.robot_devices.control_configs import ControlPipelineConfig
from lerobot.common.robot_devices.control_utils import predict_action, get_safe_torch_device
from lerobot.common.utils.utils import init_logging
from lerobot.configs import parser
from termcolor import cprint

from utils.server import PolicyServer
import time
from lerobot.configs.parser import parse_arg


def to_device_dtype(d, device, dtype):
    for key, value in d.items():
        if isinstance(value, dict):
            to_device_dtype(value, device, dtype)
        elif isinstance(value, torch.Tensor):
            if key not in ["action_is_pad"]:
                d[key] = value.to(device=device, dtype=dtype)
            else:
                d[key] = value.to(device=device)
        else:
            pass
    return d

CROP = True
OVERLAY = True

TOP_IMG_SHAPE = (843, 1133, 3) if CROP else (1080, 1920, 3)
RADAR_IMG_SHAPE = (843, 1133, 3) if OVERLAY else (364, 364, 3)
DEPTH_IMG_SHAPE = (320, 519, 3) if CROP else (400, 640, 3)
THERMAL_IMG_SHAPE = (192, 256, 3)
AUDIO_IMG_SHAPE = (843, 1133, 3) if OVERLAY else (809, 699, 3) 
#TODO: ACOUSTIC_IMG_SHAPE 

class SO101Policy:
    def __init__(
        self,
        cfg:ControlPipelineConfig,
        repo_ids: list[str] = None,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.device = device
        self.dtype = dtype

        # load policy
        cprint("Loading SO101 Policy...", "yellow")
        # Load dataset
        dataset = MultiLeRobotDataset(repo_ids)

        # Load pretrained policy
        self.policy = make_policy(cfg.policy, ds_meta=dataset.meta)
        cprint("Ready to use SO101 Policy!", "green")
        self.index = 0

    @torch.no_grad()
    def act(self, obs: dict):
        """
        obs: {
            "observation.state": tensor with shape [6],
            "observation.images.arm": tensor with shape [H, W, 3],
            "observation.images.front": tensor with shape [H, W, 3],
            "task": list with 1 string element,
            "robot_type": list with 1 string element
        }
        """
        start_time = time.perf_counter()
        # Process obs to match expected format
        processed_obs = {}

        # Handle state - ensure it's a tensor with correct shape and dtype
        if "observation.state" in obs:
            state = obs["observation.state"]
            if isinstance(state, np.ndarray):
                # Make a copy to ensure the array is writable
                state = state.copy()
                state = torch.from_numpy(state)
            elif not isinstance(state, torch.Tensor):
                state = torch.tensor(state)
            processed_obs["observation.state"] = state.to(dtype=torch.float32)
        
            # print(f"State shape: {processed_obs['observation.state'].shape}, dtype: {processed_obs['observation.state'].dtype}, value range: {torch.min(processed_obs['observation.state'])} to {torch.max(processed_obs['observation.state'])}")

        # Handle images - ensure they're tensors with correct shape and dtype
        if "observation.images.arm" in obs:
            arm_img = obs["observation.images.arm"]
            if isinstance(arm_img, np.ndarray):
                arm_img = torch.from_numpy(arm_img)
            elif not isinstance(arm_img, torch.Tensor):
                arm_img = torch.tensor(arm_img)
            
            # Resize to original expected shape [480, 640, 3] if needed
            if arm_img.shape != (480, 640, 3):
                # Convert to (C, H, W) format for resizing
                arm_img_resized = arm_img.permute(2, 0, 1).unsqueeze(0)  # Add batch dim
                arm_img_resized = torch.nn.functional.interpolate(
                    arm_img_resized.float(), 
                    size=(480, 640), 
                    mode='bilinear', 
                    align_corners=False
                )
                # Convert back to (H, W, C) format
                arm_img = arm_img_resized.squeeze(0).permute(1, 2, 0).to(dtype=torch.uint8)
            
            processed_obs["observation.images.arm"] = arm_img.to(dtype=torch.uint8)
        
            # print(f"Arm image shape: {processed_obs['observation.images.arm'].shape}, dtype: {processed_obs['observation.images.arm'].dtype}, value range: {torch.min(processed_obs['observation.images.arm'])} to {torch.max(processed_obs['observation.images.arm'])}")

        if "observation.images.front" in obs:
            front_img = obs["observation.images.front"]
            if isinstance(front_img, np.ndarray):
                front_img = torch.from_numpy(front_img)
            elif not isinstance(front_img, torch.Tensor):
                front_img = torch.tensor(front_img)
            
            # Resize to original expected shape [1080, 1920, 3] if needed
            if front_img.shape != (1080, 1920, 3):
                # Convert to (C, H, W) format for resizing
                front_img_resized = front_img.permute(2, 0, 1).unsqueeze(0)  # Add batch dim
                front_img_resized = torch.nn.functional.interpolate(
                    front_img_resized.float(), 
                    size=(1080, 1920), 
                    mode='bilinear', 
                    align_corners=False
                )
                # Convert back to (H, W, C) format
                front_img = front_img_resized.squeeze(0).permute(1, 2, 0).to(dtype=torch.uint8)
            
            processed_obs["observation.images.front"] = front_img.to(dtype=torch.uint8)

            # print(f"Front image shape: {processed_obs['observation.images.front'].shape}, dtype: {processed_obs['observation.images.front'].dtype}, value range: {torch.min(processed_obs['observation.images.front'])} to {torch.max(processed_obs['observation.images.front'])}")

        if "observation.images.top" in obs:
            front_img = obs["observation.images.top"]
            if isinstance(front_img, np.ndarray):
                front_img = torch.from_numpy(front_img)
            elif not isinstance(front_img, torch.Tensor):
                front_img = torch.tensor(front_img)
            
            # Resize to original expected shape [1080, 1920, 3] if needed
            if front_img.shape != TOP_IMG_SHAPE:
                # Convert to (C, H, W) format for resizing
                front_img_resized = front_img.permute(2, 0, 1).unsqueeze(0)  # Add batch dim
                front_img_resized = torch.nn.functional.interpolate(
                    front_img_resized.float(), 
                    size=TOP_IMG_SHAPE[:2], 
                    mode='bilinear', 
                    align_corners=False
                )
                # Convert back to (H, W, C) format
                front_img = front_img_resized.squeeze(0).permute(1, 2, 0).to(dtype=torch.uint8)
            
            processed_obs["observation.images.top"] = front_img.to(dtype=torch.uint8)

            # print(f"Top image shape: {processed_obs['observation.images.top'].shape}, dtype: {processed_obs['observation.images.top'].dtype}, value range: {torch.min(processed_obs['observation.images.top'])} to {torch.max(processed_obs['observation.images.top'])}")

        # Handle radar image - ensure tensor with correct shape [364, 364, 3] and dtype
        if "observation.images.radar" in obs:
            radar_img = obs["observation.images.radar"]
            if isinstance(radar_img, np.ndarray):
                radar_img = torch.from_numpy(radar_img)
            elif not isinstance(radar_img, torch.Tensor):
                radar_img = torch.tensor(radar_img)
            
            # Handle format conversion (CHW to HWC if needed)
            if len(radar_img.shape) == 3 and radar_img.shape[0] == 3:
                radar_img = radar_img.permute(1, 2, 0)  # CHW to HWC
            
            # Resize to expected shape [364, 364, 3] if needed
            if radar_img.shape != RADAR_IMG_SHAPE:
                # Convert to (C, H, W) format for resizing
                radar_img_resized = radar_img.permute(2, 0, 1).unsqueeze(0)  # Add batch dim
                radar_img_resized = torch.nn.functional.interpolate(
                    radar_img_resized.float(), 
                    size=RADAR_IMG_SHAPE[:2], 
                    mode='bilinear', 
                    align_corners=False
                )
                # Convert back to (H, W, C) format
                radar_img = radar_img_resized.squeeze(0).permute(1, 2, 0).to(dtype=torch.uint8)
            
            processed_obs["observation.images.radar"] = radar_img.to(dtype=torch.uint8)
        
            # print(f"Radar image shape: {processed_obs['observation.images.radar'].shape}, dtype: {processed_obs['observation.images.radar'].dtype}, value range: {torch.min(processed_obs['observation.images.radar'])} to {torch.max(processed_obs['observation.images.radar'])}")

        # Handle radar arm image - ensure tensor with correct shape [252, 252, 3] and dtype
        if "observation.images.radar_arm" in obs:
            radar_arm_img = obs["observation.images.radar_arm"]
            if isinstance(radar_arm_img, np.ndarray):
                radar_arm_img = torch.from_numpy(radar_arm_img)
            elif not isinstance(radar_arm_img, torch.Tensor):
                radar_arm_img = torch.tensor(radar_arm_img)
            
            # Handle format conversion (CHW to HWC if needed)
            if len(radar_arm_img.shape) == 3 and radar_arm_img.shape[0] == 3:
                radar_arm_img = radar_arm_img.permute(1, 2, 0)  # CHW to HWC
            
            # Resize to expected shape [252, 252, 3] if needed
            if radar_arm_img.shape != (252, 252, 3):
                # Convert to (C, H, W) format for resizing
                radar_arm_img_resized = radar_arm_img.permute(2, 0, 1).unsqueeze(0)  # Add batch dim
                radar_arm_img_resized = torch.nn.functional.interpolate(
                    radar_arm_img_resized.float(), 
                    size=(252, 252), 
                    mode='bilinear', 
                    align_corners=False
                )
                # Convert back to (H, W, C) format
                radar_arm_img = radar_arm_img_resized.squeeze(0).permute(1, 2, 0).to(dtype=torch.uint8)
            
            processed_obs["observation.images.radar_arm"] = radar_arm_img.to(dtype=torch.uint8)

            # print(f"Radar arm image shape: {processed_obs['observation.images.radar_arm'].shape}, dtype: {processed_obs['observation.images.radar_arm'].dtype}, value range: {torch.min(processed_obs['observation.images.radar_arm'])} to {torch.max(processed_obs['observation.images.radar_arm'])}")


        # Handle thermal image - ensure tensor with correct shape [192, 256, 3] and dtype
        if "observation.images.thermal" in obs:
            thermal_img = obs["observation.images.thermal"]
            if isinstance(thermal_img, np.ndarray):
                thermal_img = torch.from_numpy(thermal_img)
            elif not isinstance(thermal_img, torch.Tensor):
                thermal_img = torch.tensor(thermal_img)
            
            # Handle format conversion (CHW to HWC if needed)
            if len(thermal_img.shape) == 3 and thermal_img.shape[0] == 3:
                thermal_img = thermal_img.permute(1, 2, 0)  # CHW to HWC
            
            # Resize to expected shape [192, 256, 3] if needed
            if thermal_img.shape != THERMAL_IMG_SHAPE:
                # Convert to (C, H, W) format for resizing
                thermal_img_resized = thermal_img.permute(2, 0, 1).unsqueeze(0)  # Add batch dim
                thermal_img_resized = torch.nn.functional.interpolate(
                    thermal_img_resized.float(), 
                    size=THERMAL_IMG_SHAPE[:2], 
                    mode='bilinear', 
                    align_corners=False
                )
                # Convert back to (H, W, C) format
                thermal_img = thermal_img_resized.squeeze(0).permute(1, 2, 0).to(dtype=torch.uint8)
            
            processed_obs["observation.images.thermal"] = thermal_img.to(dtype=torch.uint8)

            # print(f"Thermal image shape: {processed_obs['observation.images.thermal'].shape}, dtype: {processed_obs['observation.images.thermal'].dtype}, value range: {torch.min(processed_obs['observation.images.thermal'])} to {torch.max(processed_obs['observation.images.thermal'])}")
       
        # Handle depth image - ensure tensor with correct shape [400, 640, 3] and dtype
        if "observation.images.depth" in obs:
            depth_img = obs["observation.images.depth"]
            if isinstance(depth_img, np.ndarray):
                depth_img = torch.from_numpy(depth_img)
            elif not isinstance(depth_img, torch.Tensor):
                depth_img = torch.tensor(depth_img)
            
            # Handle format conversion (CHW to HWC if needed)
            if len(depth_img.shape) == 3 and depth_img.shape[0] == 3:
                depth_img = depth_img.permute(1, 2, 0)  # CHW to HWC
            
            # Resize to expected shape [400, 640, 3] if needed
            if depth_img.shape != DEPTH_IMG_SHAPE:
                # Convert to (C, H, W) format for resizing
                depth_img_resized = depth_img.permute(2, 0, 1).unsqueeze(0)  # Add batch dim
                depth_img_resized = torch.nn.functional.interpolate(
                    depth_img_resized.float(), 
                    size=DEPTH_IMG_SHAPE[:2], 
                    mode='bilinear', 
                    align_corners=False
                )
                # Convert back to (H, W, C) format
                depth_img = depth_img_resized.squeeze(0).permute(1, 2, 0).to(dtype=torch.uint8)
            
            processed_obs["observation.images.depth"] = depth_img.to(dtype=torch.uint8)
            # print(f"Depth image shape: {processed_obs['observation.images.depth'].shape}, dtype: {processed_obs['observation.images.depth'].dtype}, value range: {torch.min(processed_obs['observation.images.depth'])} to {torch.max(processed_obs['observation.images.depth'])}")
       
        # Handle pressure sensor - ensure tensor with correct shape [2] and dtype
        if "observation.pressure" in obs:
            pressure = obs["observation.pressure"]
            if isinstance(pressure, np.ndarray):
                pressure = torch.from_numpy(pressure)
            elif not isinstance(pressure, torch.Tensor):
                pressure = torch.tensor(pressure)
            processed_obs["observation.pressure"] = pressure.to(dtype=torch.float32)

            # print(f"Pressure shape: {processed_obs['observation.pressure'].shape}, dtype: {processed_obs['observation.pressure'].dtype}, value range: {torch.min(processed_obs['observation.pressure'])} to {torch.max(processed_obs['observation.pressure'])}")
        
        # TODO: Acoustic
        if "observation.images.audio" in obs:
            print("Processing audio image...")
            audio_img = obs["observation.images.audio"]
            if isinstance(audio_img, np.ndarray):
                audio_img = torch.from_numpy(audio_img)
            elif not isinstance(audio_img, torch.Tensor):
                audio_img = torch.tensor(audio_img)
            
            # Handle format conversion (CHW to HWC if needed)
            if len(audio_img.shape) == 3 and audio_img.shape[0] == 3:
                audio_img = audio_img.permute(1, 2, 0)  # CHW to HWC
            
            # Resize to expected shape [400, 640, 3] if needed
            if audio_img.shape != AUDIO_IMG_SHAPE:
                # Convert to (C, H, W) format for resizing
                audio_img_resized = audio_img.permute(2, 0, 1).unsqueeze(0)  # Add batch dim
                audio_img_resized = torch.nn.functional.interpolate(
                    audio_img_resized.float(), 
                    size=AUDIO_IMG_SHAPE[:2], 
                    mode='bilinear', 
                    align_corners=False
                )
                # Convert back to (H, W, C) format
                audio_img = audio_img_resized.squeeze(0).permute(1, 2, 0).to(dtype=torch.uint8)
            # # copy a numpy version of audio_img and save it as a png file for visualization
            # audio_img_np = audio_img.cpu().numpy()
            # from PIL import Image
            # im = Image.fromarray(audio_img_np)
            # im.save(f"audio_image_{self.index}.png")
            # self.index += 1

            processed_obs["observation.images.audio"] = audio_img.to(dtype=torch.uint8)
            print(f"Audio image shape: {processed_obs['observation.images.audio'].shape}, dtype: {processed_obs['observation.images.audio'].dtype}, value range: {torch.min(processed_obs['observation.images.audio'])} to {torch.max(processed_obs['observation.images.audio'])}")

            # processed_obs["observation.images.audio"] = processed_obs["observation.images.top"].clone()

        # Handle task - ensure it's a list of strings
        if "task" in obs:
            task = obs["task"]
            if isinstance(task, str):
                processed_obs["task"] = [task]
            elif isinstance(task, list):
                processed_obs["task"] = [str(item) for item in task]
            else:
                processed_obs["task"] = [str(task)]

            # print(f"Task: {processed_obs['task']}")
        
        # Handle robot_type - ensure it's a list of strings
        if "robot_type" in obs:
            robot_type = obs["robot_type"]
            if isinstance(robot_type, str):
                processed_obs["robot_type"] = [robot_type]
            elif isinstance(robot_type, list):
                processed_obs["robot_type"] = [str(item) for item in robot_type]
            else:
                processed_obs["robot_type"] = [str(robot_type)]


        # print(f"Robot type: {processed_obs['robot_type']}")

        pred_action = predict_action(
                    processed_obs, self.policy, get_safe_torch_device(self.policy.config.device), self.policy.config.use_amp
                )

        action = pred_action.float().cpu().numpy()
        end_time = time.perf_counter()
        # cprint(f"Action prediction took {end_time - start_time:.4f} seconds, effective FPS: {1 / (end_time - start_time):.2f}", "blue")
        # print(f"Action shape: {action.shape}, dtype: {action.dtype}, value range: {np.min(action)} to {np.max(action)}")
        return action

    def __call__(self, obs: dict):
        return self.act(obs)
    
    def reset(self):
        self.policy.reset()
        print("Policy reset called.")

@parser.wrap()
def control_robot_server(cfg: ControlPipelineConfig):
    init_logging()

    policy = SO101Policy(
        cfg=cfg.control,
        repo_ids=[f"${HF_USER}/cold_drink_total_overlay"],
        device="cuda",
        dtype=torch.float32,
    )
    server = PolicyServer(policy, host="0.0.0.0", port=12346, model_path=MODEL_PATH)
    server.run()


if __name__ == "__main__":
    # Get the path directly from CLI args
    MODEL_PATH = parse_arg("control.policy.path", sys.argv[1:])
    control_robot_server()
