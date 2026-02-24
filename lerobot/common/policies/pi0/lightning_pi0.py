"""
PyTorch Lightning wrapper for PI0 models to enable distributed training.
This is a minimal wrapper that preserves the original training logic.
"""

import time
from contextlib import nullcontext
from typing import Any, Dict, Optional

import torch
import pytorch_lightning as pl
from torch.amp import GradScaler
from torch.optim import Optimizer

from lerobot.common.policies.pi0.modeling_pi0 import PI0Policy
from lerobot.common.policies.pi0.configuration_pi0 import PI0Config
from lerobot.common.policies.utils import get_device_from_parameters
from lerobot.common.utils.utils import has_method
from lerobot.scripts.train import update_policy
from lerobot.common.utils.logging_utils import MetricsTracker, AverageMeter


class LightningPI0(pl.LightningModule):
    """
    PyTorch Lightning wrapper for PI0 that preserves original training logic.
    
    This is a minimal wrapper around PI0Policy that uses the exact same
    training logic as the original train.py script.
    """
    
    def __init__(
        self,
        config: PI0Config,
        dataset_stats: Optional[Dict] = None,
        train_config: Optional[Any] = None,
        pretrained_policy: Optional[Any] = None,
        **kwargs
    ):
        super().__init__()
        
        self.config = config
        self.train_config = train_config
        self.dataset_stats = dataset_stats
        
        # Use pretrained policy if provided, otherwise create new one
        if pretrained_policy is not None:
            self.policy = pretrained_policy
        else:
            # Create the original PI0Policy - this is the same as in make_policy()
            self.policy = PI0Policy(config, dataset_stats)
        
        # Ensure policy is in training mode for fine-tuning
        self.policy.train()
        
        # Use manual optimization to match original training logic
        self.automatic_optimization = False
        
        # Initialize grad scaler for AMP (same as original train.py)
        self.grad_scaler = None
        
        # Store hyperparameters for Lightning
        self.save_hyperparameters({
            "config": config.to_dict() if hasattr(config, 'to_dict') else vars(config),
            "dataset_stats": dataset_stats
        })
        
        # Initialize metrics tracker like original train.py
        self.train_metrics = {
            "loss": AverageMeter("loss", ":.3f"),
            "grad_norm": AverageMeter("grdn", ":.3f"),
            "lr": AverageMeter("lr", ":0.1e"),
            "update_s": AverageMeter("updt_s", ":.3f"),
        }
        
    def setup(self, stage: str = None) -> None:
        """Initialize grad scaler after device setup and configure fine-tuning settings."""
        if self.grad_scaler is None:
            device = get_device_from_parameters(self.policy)
            self.grad_scaler = GradScaler(device.type, enabled=self.config.use_amp)
        
        # Apply fine-tuning settings from configuration
        self._configure_fine_tuning()
    
    def _configure_fine_tuning(self):
        """Configure which parts of the model should be trainable based on config settings."""
        # Start by setting the entire policy to training mode
        self.policy.train()
        
        # Apply fine-tuning settings
        if hasattr(self.config, 'freeze_vision_encoder') and self.config.freeze_vision_encoder:
            # Freeze vision encoder parameters
            if hasattr(self.policy, 'model') and hasattr(self.policy.model, 'vision_encoder'):
                for param in self.policy.model.vision_encoder.parameters():
                    param.requires_grad = False
                self.policy.model.vision_encoder.eval()
                print("Vision encoder frozen for fine-tuning")
        
        if hasattr(self.config, 'train_expert_only') and self.config.train_expert_only:
            # Only train the expert/action head, freeze everything else
            for name, param in self.policy.named_parameters():
                if 'expert' not in name.lower() and 'action' not in name.lower():
                    param.requires_grad = False
            print("Training expert/action head only")
        
        if hasattr(self.config, 'train_state_proj') and not self.config.train_state_proj:
            # Freeze state projection if specified
            if hasattr(self.policy, 'model') and hasattr(self.policy.model, 'state_proj'):
                for param in self.policy.model.state_proj.parameters():
                    param.requires_grad = False
                print("State projection frozen")
        
        # Count trainable parameters
        trainable_params = sum(p.numel() for p in self.policy.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.policy.parameters())
        print(f"Fine-tuning setup: {trainable_params:,} / {total_params:,} parameters trainable ({100*trainable_params/total_params:.1f}%)")
    
    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Forward pass - delegates to the original PI0Policy.forward()"""
        return self.policy.forward(batch)
    
    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """
        Training step that uses the exact same logic as original train.py update_policy()
        """
        optimizer = self.optimizers()
        lr_scheduler = self.lr_schedulers()
        
        # Create metrics tracker instance for this step
        train_tracker = MetricsTracker(
            batch_size=len(batch[list(batch.keys())[0]]),
            num_frames=getattr(self.train_config, 'dataset_num_frames', 1),  # Use actual dataset frames or default to 1
            num_episodes=getattr(self.train_config, 'dataset_num_episodes', 1),  # Use actual dataset episodes or default to 1
            metrics=self.train_metrics.copy(),
            initial_step=self.global_step
        )
        
        # Use the original update_policy function - this preserves all original logic
        train_tracker, output_dict = update_policy(
            train_metrics=train_tracker,
            policy=self.policy,
            batch=batch,
            optimizer=optimizer,
            grad_clip_norm=self.train_config.optimizer.grad_clip_norm if self.train_config else self.config.optimizer_grad_clip_norm,
            grad_scaler=self.grad_scaler,
            lr_scheduler=lr_scheduler,
            use_amp=self.config.use_amp,
            lock=None,  # No lock needed in Lightning
        )
        
        # Log metrics
        loss = train_tracker.loss.val if hasattr(train_tracker.loss, 'val') else train_tracker.loss
        grad_norm = train_tracker.grad_norm.val if hasattr(train_tracker.grad_norm, 'val') else train_tracker.grad_norm
        lr = train_tracker.lr.val if hasattr(train_tracker.lr, 'val') else train_tracker.lr
        
        self.log("train_loss", loss, prog_bar=True, sync_dist=True)
        self.log("grad_norm", grad_norm, sync_dist=True)
        self.log("learning_rate", lr, sync_dist=True)
        
        # Log additional metrics from output_dict if available
        if output_dict:
            for key, value in output_dict.items():
                if isinstance(value, (int, float, torch.Tensor)):
                    if isinstance(value, torch.Tensor) and value.numel() == 1:
                        self.log(f"train_{key}", value.item(), sync_dist=True)
                    elif isinstance(value, (int, float)):
                        self.log(f"train_{key}", value, sync_dist=True)
        
        # Ensure we return a proper scalar tensor or None for manual optimization
        if isinstance(loss, torch.Tensor):
            if loss.numel() == 1:
                return loss.detach()  # Return detached scalar tensor
            else:
                return loss.mean().detach()  # Reduce to scalar if needed
        elif loss is not None:
            return torch.tensor(float(loss), device=self.device)
        else:
            return None  # No return for manual optimization
    
    def configure_optimizers(self):
        """
        Configure optimizers using the original LeRobot factory logic.
        This ensures the same optimizer and scheduler as the original training.
        """
        if self.train_config:
            # Use the original make_optimizer_and_scheduler from factory
            from lerobot.common.optim.factory import make_optimizer_and_scheduler
            optimizer, lr_scheduler = make_optimizer_and_scheduler(self.train_config, self.policy)
            
            if lr_scheduler is not None:
                return {
                    "optimizer": optimizer,
                    "lr_scheduler": {
                        "scheduler": lr_scheduler,
                        "interval": "step",  # Step-based scheduling like original
                        "frequency": 1,
                    }
                }
            else:
                return optimizer
        else:
            # Fallback to simple AdamW if no train_config
            return torch.optim.AdamW(
                self.policy.parameters(),
                lr=self.config.optimizer_lr,
                weight_decay=0.01
            )
    
    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Save the policy state in the same format as original training."""
        # Store the policy state dict in the same format as original checkpoints
        checkpoint['policy_state_dict'] = self.policy.state_dict()
    
    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Load the policy state from original format checkpoints."""
        if 'policy_state_dict' in checkpoint:
            self.policy.load_state_dict(checkpoint['policy_state_dict'])
    
    @property
    def policy_for_inference(self) -> PI0Policy:
        """Get the wrapped policy for inference (same interface as original)."""
        return self.policy
        
    def predict_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict[str, torch.Tensor]:
        """Prediction step for inference."""
        return self.forward(batch)
    
    def get_progress_bar_dict(self):
        """Customize the progress bar."""
        # Don't show the version number in the progress bar
        items = super().get_progress_bar_dict()
        items.pop("v_num", None)
        return items
