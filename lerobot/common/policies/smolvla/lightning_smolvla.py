"""
PyTorch Lightning wrapper for SmolVLA models to enable distributed training.
This is a minimal wrapper that preserves the original training logic with DTensor compatibility disabled.
"""

import os
import time
from contextlib import nullcontext
from typing import Any, Dict, Optional, Union

# Disable DTensor BEFORE importing torch to prevent any DTensor initialization
os.environ["TORCH_DISTRIBUTED_DISABLE_DTENSOR"] = "1"
os.environ["TORCH_DISABLE_DTENSOR"] = "1"
os.environ["TORCH_DISTRIBUTED_USE_DTENSOR"] = "0"
os.environ["TORCH_DTENSOR_DISABLE"] = "1"
os.environ["TORCH_DISTRIBUTED_TENSOR_DISABLE"] = "1"
os.environ["PYTORCH_DISABLE_DTENSOR"] = "1"

import torch
import pytorch_lightning as pl
from torch.amp import GradScaler
from torch.optim import Optimizer

# Completely disable DTensor support to prevent mixing issues with DDP
# DTensor causes aten.cat.default errors when mixed with regular tensors during DDP initialization
try:
    # Disable DTensor at PyTorch level immediately after import
    if hasattr(torch.distributed, '_tensor'):
        torch.distributed._tensor.DTENSOR_ENABLED = False
    if hasattr(torch, '_C') and hasattr(torch._C, '_set_dtensor_enabled'):
        torch._C._set_dtensor_enabled(False)
    
    # Don't patch the dispatch mechanism - this causes issues with regular PyTorch operations
    # Instead, rely on environment variables and PyTorch-level disabling
    
    # Disable device mesh initialization which can trigger DTensor
    if hasattr(torch.distributed, 'device_mesh'):
        original_init = getattr(torch.distributed.device_mesh, 'init_device_mesh', None)
        if original_init:
            def disabled_init_device_mesh(*args, **kwargs):
                raise RuntimeError("Device mesh initialization disabled for DDP compatibility")
            torch.distributed.device_mesh.init_device_mesh = disabled_init_device_mesh
            
except (AttributeError, ImportError, TypeError):
    pass  # DTensor controls not available in this PyTorch version

# Mark DTensor as completely unavailable
DTENSOR_AVAILABLE = False
DTensor = None
from_local = None
to_local = None
init_device_mesh = None

from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.common.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.common.policies.utils import get_device_from_parameters
from lerobot.common.utils.utils import has_method
from lerobot.scripts.train import update_policy
from lerobot.common.utils.logging_utils import MetricsTracker, AverageMeter



def ensure_tensor_consistency(tensor: Union[torch.Tensor, Any], target_type: str = 'torch') -> torch.Tensor:
    """
    Ensure tensor consistency - simplified version that only handles torch.Tensor.
    DTensor support is completely disabled to prevent DDP mixing issues.
    
    Args:
        tensor: Input tensor (should be torch.Tensor)
        target_type: Target type (ignored, always returns torch.Tensor)
    
    Returns:
        The input tensor as torch.Tensor
    """
    # Since DTensor is disabled, all tensors should be torch.Tensor
    if not isinstance(tensor, torch.Tensor):
        raise RuntimeError(f"Expected torch.Tensor, got {type(tensor)}. DTensor is disabled for DDP compatibility.")
    return tensor


def convert_batch_tensors_to_torch(batch: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ensure all tensors in a batch dictionary are regular torch.Tensors.
    This is a simplified version since DTensor is completely disabled.
    """
    converted_batch = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            converted_batch[key] = value
        elif isinstance(value, dict):
            converted_batch[key] = convert_batch_tensors_to_torch(value)
        elif isinstance(value, (list, tuple)):
            converted_batch[key] = type(value)(
                item if isinstance(item, torch.Tensor) else item
                for item in value
            )
        else:
            converted_batch[key] = value
    
    return converted_batch


def safe_tensor_operation(operation_fn, *tensors, **kwargs):
    """
    Safely perform tensor operations - simplified version since DTensor is disabled.
    All tensors should already be torch.Tensor.
    """
    # Verify all inputs are torch.Tensor (no DTensor should exist)
    for i, tensor in enumerate(tensors):
        if hasattr(tensor, '__class__') and 'DTensor' in str(tensor.__class__):
            raise RuntimeError(f"DTensor detected in position {i}. This should not happen as DTensor is disabled.")
    
    return operation_fn(*tensors, **kwargs)


class LightningSmolVLA(pl.LightningModule):
    """
    PyTorch Lightning wrapper for SmolVLA that preserves original training logic.
    
    This is a minimal wrapper around SmolVLAPolicy that uses the exact same
    training logic as the original train.py script.
    """
    
    def __init__(
        self,
        config: SmolVLAConfig,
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
            # Create the original SmolVLAPolicy - this is the same as in make_policy()
            self.policy = SmolVLAPolicy(config, dataset_stats)
        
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
        
        # Debug: Print distributed training information
        if hasattr(self.trainer, 'world_size') and self.trainer.world_size > 1:
            print(f"Distributed training setup:")
            print(f"  World size: {self.trainer.world_size}")
            print(f"  Global rank: {self.trainer.global_rank}")
            print(f"  Local rank: {self.trainer.local_rank}")
            print(f"  Number of nodes: {self.trainer.num_nodes}")
            print(f"  Number of devices: {getattr(self.trainer, 'num_devices', 'unknown')}")
            print(f"  Device IDs: {getattr(self.trainer, 'device_ids', 'unknown')}")
        
        # Apply fine-tuning settings from configuration
        self._configure_fine_tuning()
        
        # Ensure all model parameters are regular tensors for DDP compatibility
        self._ensure_tensor_compatibility()
        
        # Force disable DTensor operations at the module level
        self._disable_dtensor_operations()
        
        # Remove any tensor parallel hooks that expect DTensor objects
        self._remove_tensor_parallel_hooks()
        
        # Specifically disable Transformers tensor parallel integration
        self._disable_transformers_tensor_parallel()
        
        # Add hook to monitor model wrapping
        self._add_model_wrapping_monitor()
    
    def _disable_dtensor_operations(self):
        """Disable DTensor operations at the module level to prevent runtime issues."""
        def patch_module_forward(module):
            """Patch module forward to prevent DTensor operations."""
            if hasattr(module, '_original_forward'):
                return  # Already patched
            
            original_forward = module.forward
            
            def dtensor_safe_forward(self, *args, **kwargs):
                # Convert all input tensors to regular tensors
                safe_args = []
                for arg in args:
                    if hasattr(arg, '__class__') and 'DTensor' in str(arg.__class__):
                        if hasattr(arg, 'to_local') and callable(arg.to_local):
                            safe_args.append(arg.to_local())
                        else:
                            safe_args.append(arg)
                    else:
                        safe_args.append(arg)
                
                safe_kwargs = {}
                for k, v in kwargs.items():
                    if hasattr(v, '__class__') and 'DTensor' in str(v.__class__):
                        if hasattr(v, 'to_local') and callable(v.to_local):
                            safe_kwargs[k] = v.to_local()
                        else:
                            safe_kwargs[k] = v
                    else:
                        safe_kwargs[k] = v
                
                # Call original forward with safe tensors
                result = original_forward(*safe_args, **safe_kwargs)
                
                # Ensure output is also regular tensor
                if hasattr(result, '__class__') and 'DTensor' in str(result.__class__):
                    if hasattr(result, 'to_local') and callable(result.to_local):
                        result = result.to_local()
                
                return result
            
            module.forward = dtensor_safe_forward.__get__(module, module.__class__)
            module._original_forward = original_forward
        
        # Apply to all Linear layers and attention modules that might use DTensor
        for name, module in self.policy.named_modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.MultiheadAttention)):
                patch_module_forward(module)
    
    def _remove_tensor_parallel_hooks(self):
        """Remove tensor parallel hooks that expect DTensor objects."""
        def remove_hooks_recursive(module, path=""):
            """Recursively remove tensor parallel hooks from all modules."""
            # Remove forward hooks that might be related to tensor parallel
            if hasattr(module, '_forward_hooks'):
                hooks_to_remove = []
                for hook_id, hook in module._forward_hooks.items():
                    # Check if this is a tensor parallel hook
                    if (hasattr(hook, '__name__') and 'tensor_parallel' in hook.__name__) or \
                       (hasattr(hook, '__module__') and hook.__module__ and 'tensor_parallel' in hook.__module__) or \
                       (hasattr(hook, 'func') and hasattr(hook.func, '__module__') and 
                        hook.func.__module__ and 'tensor_parallel' in hook.func.__module__):
                        hooks_to_remove.append(hook_id)

                
                for hook_id in hooks_to_remove:
                    del module._forward_hooks[hook_id]
            
            # Also check for backward hooks
            if hasattr(module, '_backward_hooks'):
                hooks_to_remove = []
                for hook_id, hook in module._backward_hooks.items():
                    if (hasattr(hook, '__name__') and 'tensor_parallel' in hook.__name__) or \
                       (hasattr(hook, '__module__') and hook.__module__ and 'tensor_parallel' in hook.__module__) or \
                       (hasattr(hook, 'func') and hasattr(hook.func, '__module__') and 
                        hook.func.__module__ and 'tensor_parallel' in hook.func.__module__):
                        hooks_to_remove.append(hook_id)
                        print(f"Removing tensor parallel backward hook from {path}")
                
                for hook_id in hooks_to_remove:
                    del module._backward_hooks[hook_id]
            
            # Recursively process children
            for name, child in module.named_children():
                remove_hooks_recursive(child, f"{path}.{name}" if path else name)
        
        print("Removing tensor parallel hooks that expect DTensor objects...")
        remove_hooks_recursive(self.policy, "policy")
        print("✓ Tensor parallel hooks removed")
    
    def _disable_transformers_tensor_parallel(self):
        """Completely disable Transformers tensor parallel integration that expects DTensor objects."""
        hooks_removed = 0
        
        def remove_all_tp_hooks_recursive(module, path=""):
            """Aggressively remove ALL tensor parallel hooks from all modules."""
            nonlocal hooks_removed
            
            # Remove forward hooks
            if hasattr(module, '_forward_hooks') and module._forward_hooks:
                hooks_to_remove = []
                for hook_id, hook in list(module._forward_hooks.items()):
                    hook_str = str(hook)
                    hook_module = getattr(hook, '__module__', '') or ''
                    hook_name = getattr(hook, '__name__', '') or ''
                    
                    # Check for tensor parallel related hooks
                    is_tp_hook = (
                        'tensor_parallel' in hook_str.lower() or
                        'tensor_parallel' in hook_module.lower() or
                        'tensor_parallel' in hook_name.lower() or
                        'placements' in hook_str or
                        'device_mesh' in hook_str or
                        'lambda' in hook_str and ('outputs' in hook_str or 'placement' in hook_str)
                    )
                    
                    if is_tp_hook:
                        hooks_to_remove.append(hook_id)
                        hooks_removed += 1
                
                for hook_id in hooks_to_remove:
                    del module._forward_hooks[hook_id]
            
            # Remove backward hooks
            if hasattr(module, '_backward_hooks') and module._backward_hooks:
                hooks_to_remove = []
                for hook_id, hook in list(module._backward_hooks.items()):
                    hook_str = str(hook)
                    hook_module = getattr(hook, '__module__', '') or ''
                    hook_name = getattr(hook, '__name__', '') or ''
                    
                    is_tp_hook = (
                        'tensor_parallel' in hook_str.lower() or
                        'tensor_parallel' in hook_module.lower() or
                        'tensor_parallel' in hook_name.lower() or
                        'placements' in hook_str or
                        'device_mesh' in hook_str
                    )
                    
                    if is_tp_hook:
                        hooks_to_remove.append(hook_id)
                        hooks_removed += 1
                        print(f"Removing tensor parallel backward hook from {path}")
                
                for hook_id in hooks_to_remove:
                    del module._backward_hooks[hook_id]
            
            # Process all children recursively
            for name, child in module.named_children():
                child_path = f"{path}.{name}" if path else name
                remove_all_tp_hooks_recursive(child, child_path)
        
        print("Aggressively removing ALL tensor parallel hooks...")
        remove_all_tp_hooks_recursive(self.policy, "policy")
        
        # Also try to patch the transformers tensor parallel module directly
        try:
            import transformers.integrations.tensor_parallel as tp
            
            # Completely disable the output preparation function
            def disabled_prepare_output_fn(module, outputs, device_mesh):
                """Disabled version that just returns outputs as-is."""
                return outputs
            
            if hasattr(tp, '_prepare_output_fn'):
                tp._prepare_output_fn = disabled_prepare_output_fn
                print("✓ Transformers tensor parallel output preparation completely disabled")
            
            # Also disable any other tensor parallel functions
            if hasattr(tp, 'parallelize_module'):
                original_parallelize = tp.parallelize_module
                def disabled_parallelize_module(*args, **kwargs):
                    return args[0]  # Return the module unchanged
                tp.parallelize_module = disabled_parallelize_module
                print("✓ Transformers parallelize_module disabled")
                
        except (ImportError, AttributeError) as e:
            print(f"Could not patch Transformers tensor parallel module: {e}")
        
        print(f"✓ Removed {hooks_removed} tensor parallel hooks total")
    
    def _add_model_wrapping_monitor(self):
        """Add hooks to monitor when the model gets wrapped by DDP."""
        print("Adding model wrapping monitor...")
        
        def check_weight_shapes(message):
            """Check and print weight shapes with a message."""
            print(f"WEIGHT MONITOR [{message}]: Model type: {type(self.policy.model).__name__}")
            try:
                if hasattr(self.policy.model, 'get_vlm_model'):
                    vlm_shape = self.policy.model.get_vlm_model().text_model.layers[0].self_attn.q_proj.weight.shape
                    expert_shape = self.policy.model.lm_expert.layers[0].self_attn.q_proj.weight.shape
                    print(f"WEIGHT MONITOR [{message}]: VLM q_proj: {vlm_shape}, Expert q_proj: {expert_shape}")
                elif hasattr(self.policy.model, 'model') and hasattr(self.policy.model.model, 'get_vlm_model'):
                    vlm_shape = self.policy.model.model.get_vlm_model().text_model.layers[0].self_attn.q_proj.weight.shape
                    expert_shape = self.policy.model.model.lm_expert.layers[0].self_attn.q_proj.weight.shape
                    print(f"WEIGHT MONITOR [{message}]: VLM q_proj: {vlm_shape}, Expert q_proj: {expert_shape}")
                else:
                    print(f"WEIGHT MONITOR [{message}]: Cannot access weight shapes - model structure changed")
            except Exception as e:
                print(f"WEIGHT MONITOR [{message}]: Error checking shapes: {e}")
        
        # Check initial state
        check_weight_shapes("INITIAL")
        
        # Store original methods to monitor wrapping
        if hasattr(self.trainer, 'strategy') and hasattr(self.trainer.strategy, 'setup'):
            original_strategy_setup = self.trainer.strategy.setup
            
            def monitored_strategy_setup(*args, **kwargs):
                check_weight_shapes("BEFORE_STRATEGY_SETUP")
                result = original_strategy_setup(*args, **kwargs)
                check_weight_shapes("AFTER_STRATEGY_SETUP")
                return result
            
            self.trainer.strategy.setup = monitored_strategy_setup
        
        print("✓ Model wrapping monitor added")
    
    def _ensure_tensor_compatibility(self):
        """
        Ensure all model parameters and buffers are regular torch.Tensors.
        This prevents DTensor/torch.Tensor mixing issues during DDP initialization.
        """
        dtensor_found = False
        
        # Check and convert parameters - be more thorough
        for name, param in self.policy.named_parameters():
            if hasattr(param, '__class__') and 'DTensor' in str(param.__class__):
                dtensor_found = True
                
                # Convert DTensor to regular tensor
                if hasattr(param, 'to_local') and callable(param.to_local):
                    with torch.no_grad():
                        local_param = param.to_local()
                        # Replace the parameter
                        module_path = name.split('.')
                        parent_module = self.policy
                        for path_part in module_path[:-1]:
                            parent_module = getattr(parent_module, path_part)
                        # Create a new parameter that's definitely a regular tensor
                        new_param = torch.nn.Parameter(local_param.clone().detach())
                        setattr(parent_module, module_path[-1], new_param)
        
        # Check and convert buffers - be more thorough  
        for name, buffer in self.policy.named_buffers():
            if hasattr(buffer, '__class__') and 'DTensor' in str(buffer.__class__):
                dtensor_found = True
                
                # Convert DTensor to regular tensor
                if hasattr(buffer, 'to_local') and callable(buffer.to_local):
                    with torch.no_grad():
                        local_buffer = buffer.to_local()
                        # Replace the buffer
                        module_path = name.split('.')
                        parent_module = self.policy
                        for path_part in module_path[:-1]:
                            parent_module = getattr(parent_module, path_part)
                        # Create a new buffer that's definitely a regular tensor
                        new_buffer = local_buffer.clone().detach()
                        parent_module.register_buffer(module_path[-1], new_buffer)
        
        # Also ensure all nested modules are using regular tensors
        self._convert_module_to_regular_tensors(self.policy)
        
        if dtensor_found:
            print("✓ All DTensor components converted to torch.Tensor for DDP compatibility")
        else:
            print("✓ All model components verified as torch.Tensor - ready for DDP")
    
    def _convert_module_to_regular_tensors(self, module):
        """Recursively ensure all tensors in a module are regular torch.Tensor."""
        for name, child in module.named_children():
            # Recursively process child modules
            self._convert_module_to_regular_tensors(child)
            
            # Check if the child module itself has any DTensor attributes
            for attr_name in dir(child):
                if not attr_name.startswith('_'):
                    try:
                        attr = getattr(child, attr_name)
                        if hasattr(attr, '__class__') and 'DTensor' in str(attr.__class__):
                            if hasattr(attr, 'to_local') and callable(attr.to_local):
                                with torch.no_grad():
                                    regular_tensor = attr.to_local().clone().detach()
                                    setattr(child, attr_name, regular_tensor)
                                    print(f"Converted DTensor attribute {name}.{attr_name} to regular tensor")
                    except (AttributeError, RuntimeError):
                        continue  # Skip attributes that can't be accessed
    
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
        """Forward pass - delegates to the original SmolVLAPolicy.forward() with all tensors as torch.Tensor."""
        # Convert batch if needed (should be no-op since DTensor is disabled)
        safe_batch = convert_batch_tensors_to_torch(batch)
        
        # Call the policy forward method
        result = self.policy.forward(safe_batch)
        
        # Ensure all outputs are regular tensors
        if isinstance(result, dict):
            result = convert_batch_tensors_to_torch(result)
        
        return result
    
    def _force_convert_all_tensors(self):
        """Force conversion of any remaining DTensor components."""
        print("Force converting all tensors in the model...")
        
        def convert_tensor_recursive(obj, path=""):
            """Recursively convert any DTensor to regular tensor."""
            if hasattr(obj, '__class__') and 'DTensor' in str(obj.__class__):
                if hasattr(obj, 'to_local') and callable(obj.to_local):
                    return obj.to_local().clone().detach()
            
            if isinstance(obj, torch.nn.Module):
                # Convert parameters
                for name, param in obj.named_parameters(recurse=False):
                    if hasattr(param, '__class__') and 'DTensor' in str(param.__class__):
                        if hasattr(param, 'to_local') and callable(param.to_local):
                            with torch.no_grad():
                                new_param = torch.nn.Parameter(param.to_local().clone().detach())
                                setattr(obj, name, new_param)
                                print(f"Force converted parameter: {path}.{name}")
                
                # Convert buffers
                for name, buffer in obj.named_buffers(recurse=False):
                    if hasattr(buffer, '__class__') and 'DTensor' in str(buffer.__class__):
                        if hasattr(buffer, 'to_local') and callable(buffer.to_local):
                            with torch.no_grad():
                                new_buffer = buffer.to_local().clone().detach()
                                obj.register_buffer(name, new_buffer)
                                print(f"Force converted buffer: {path}.{name}")
                
                # Recursively process children
                for name, child in obj.named_children():
                    convert_tensor_recursive(child, f"{path}.{name}" if path else name)
            
            return obj
        
        convert_tensor_recursive(self.policy, "policy")
    
    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """
        Training step that uses the exact same logic as original train.py update_policy()
        for distributed training.
        """
        optimizer = self.optimizers()
        lr_scheduler = self.lr_schedulers()
        
        # Convert any DTensors to torch.Tensors to prevent mixing issues during training
        safe_batch = convert_batch_tensors_to_torch(batch)
        
        
        # Create metrics tracker instance for this step
        train_tracker = MetricsTracker(
            batch_size=len(safe_batch[list(safe_batch.keys())[0]]),
            num_frames=getattr(self.train_config, 'dataset_num_frames', 1),  # Use actual dataset frames or default to 1
            num_episodes=getattr(self.train_config, 'dataset_num_episodes', 1),  # Use actual dataset episodes or default to 1
            metrics=self.train_metrics.copy(),
            initial_step=self.global_step
        )
        
        # Use the original update_policy function
        try:
            train_tracker, output_dict = update_policy(
                train_metrics=train_tracker,
                policy=self.policy,
                batch=safe_batch,
                optimizer=optimizer,
                grad_clip_norm=self.train_config.optimizer.grad_clip_norm if self.train_config else self.config.optimizer_grad_clip_norm,
                grad_scaler=self.grad_scaler,
                lr_scheduler=lr_scheduler,
                use_amp=self.config.use_amp,
                lock=None,  # No lock needed in Lightning
            )
        except RuntimeError as e:
            if "is invalid for input of size" in str(e):
                print(f"Shape mismatch error: {e}")
                print("This might be due to distributed training batch size or model configuration issues.")
                
                # Get the actual batch size being used
                actual_batch_size = safe_batch[list(safe_batch.keys())[0]].shape[0]
                print(f"Actual batch size per GPU: {actual_batch_size}")
                
                # Check if this is a batch size divisibility issue
                if hasattr(self.trainer, 'world_size') and self.trainer.world_size > 1:
                    global_batch_size = actual_batch_size * self.trainer.world_size
                    print(f"Global batch size across all GPUs: {global_batch_size}")
                raise  # Re-raise the shape error for debugging
            else:
                raise  # Re-raise other errors
        
        # Log metrics - all should be regular torch.Tensors
        loss = train_tracker.loss.val if hasattr(train_tracker.loss, 'val') else train_tracker.loss
        grad_norm = train_tracker.grad_norm.val if hasattr(train_tracker.grad_norm, 'val') else train_tracker.grad_norm
        lr = train_tracker.lr.val if hasattr(train_tracker.lr, 'val') else train_tracker.lr
        
        self.log("train_loss", loss, prog_bar=True, sync_dist=True)
        self.log("grad_norm", grad_norm, sync_dist=True)
        self.log("learning_rate", lr, sync_dist=True)
        
        # Log additional metrics from output_dict if available
        if output_dict:
            for key, value in output_dict.items():
                # Skip logging 'loss' to avoid duplicate train_loss logging
                if key == 'loss':
                    continue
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
                # Use safe tensor operation for mean
                return safe_tensor_operation(torch.mean, loss).detach()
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
    def policy_for_inference(self) -> SmolVLAPolicy:
        """Get the wrapped policy for inference (same interface as original)."""
        return self.policy
    
    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Validation step - all tensors should be regular torch.Tensor."""
        # Convert batch if needed (should be no-op since DTensor is disabled)
        safe_batch = convert_batch_tensors_to_torch(batch)
        output = self.forward(safe_batch)
        
        loss = output.get("loss", None)
        if loss is not None:
            self.log("val_loss", loss, prog_bar=True, sync_dist=True)
            return loss
        
        return torch.tensor(0.0, device=self.device)
    
    def predict_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict[str, torch.Tensor]:
        """Prediction step - all tensors should be regular torch.Tensor."""
        # Convert batch if needed (should be no-op since DTensor is disabled)
        safe_batch = convert_batch_tensors_to_torch(batch)
        return self.forward(safe_batch)
    
    def on_train_epoch_start(self):
        """Called at the start of each training epoch."""
        self.policy.train()
    
    def on_validation_epoch_start(self):
        """Called at the start of each validation epoch."""
        self.policy.eval()
    
    def get_progress_bar_dict(self):
        """Customize the progress bar."""
        # Don't show the version number in the progress bar
        items = super().get_progress_bar_dict()
        items.pop("v_num", None)
        return items
