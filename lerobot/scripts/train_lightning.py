#!/usr/bin/env python

"""
Lightning-based training script for PI0 and SmolVLA models with distributed training support.
"""

import os
import logging
import time
from pathlib import Path
from typing import Optional, Dict, Any

import torch

import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint, 
    LearningRateMonitor, 
    EarlyStopping,
    StochasticWeightAveraging
)
from pytorch_lightning.loggers import WandbLogger, TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy, DeepSpeedStrategy
from pytorch_lightning.plugins.environments import SLURMEnvironment

from lerobot.common.datasets.factory import make_dataset
from lerobot.common.policies.factory import make_policy
from lerobot.common.policies.pi0.lightning_pi0 import LightningPI0
from lerobot.common.policies.pi0.configuration_pi0 import PI0Config
from lerobot.common.policies.smolvla.lightning_smolvla import LightningSmolVLA
from lerobot.common.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs import parser
from lerobot.configs.policies import PreTrainedConfig


class LeRobotProgressCallback(pl.Callback):
    """Custom callback to mimic the original train.py logging format."""
    
    def __init__(self, log_freq: int = 250):
        super().__init__()
        self.log_freq = log_freq
        self.start_time = None
        
    def on_train_start(self, trainer, pl_module):
        """Called when training starts."""
        self.start_time = time.time()
        
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Called after each training batch - mimics original train.py logging."""
        if self.start_time is None:
            self.start_time = time.time()
            
        # Only log every log_freq steps
        if trainer.global_step % self.log_freq == 0 and trainer.global_step > 0:
            # Get metrics from the logged values
            logged_metrics = trainer.logged_metrics
            
            # Extract metrics with fallbacks
            loss = logged_metrics.get('train_loss', 0.0)
            grad_norm = logged_metrics.get('grad_norm', 0.0)
            lr = logged_metrics.get('learning_rate', 0.0)
            
            # Calculate derived metrics
            step_k = trainer.global_step // 1000
            samples = trainer.global_step * trainer.datamodule.train_config.batch_size * trainer.num_devices
            samples_k = samples // 1000
            
            # Estimate episodes (approximate)
            batch_size = trainer.datamodule.train_config.batch_size
            
            # Calculate epochs and episodes using dataset information
            if hasattr(trainer.datamodule, 'train_dataset') and trainer.datamodule.train_dataset:
                dataset_size = len(trainer.datamodule.train_dataset)
                epoch_approx = (trainer.global_step * batch_size * trainer.num_devices) / dataset_size
                
                # Calculate episode approximation using dataset metadata if available
                if hasattr(trainer.datamodule.train_dataset, 'meta') and hasattr(trainer.datamodule.train_dataset.meta, 'total_episodes'):
                    # Use actual episode count from dataset metadata
                    total_episodes = trainer.datamodule.train_dataset.meta.total_episodes
                    samples_processed = trainer.global_step * batch_size * trainer.num_devices
                    episode_approx = (samples_processed * total_episodes) / dataset_size
                else:
                    print('WARNING: Dataset metadata not available for episode approximation.')
                    # Fallback to the old method if metadata is not available
                    episode_approx = trainer.global_step * batch_size // 50  # Rough estimate
            else:
                print('WARNING: No training dataset available for epoch/episode approximation.')
                epoch_approx = 0.0
                episode_approx = trainer.global_step * batch_size // 50  # Rough estimate
            
            # Calculate timing
            elapsed = time.time() - self.start_time
            update_time = elapsed / max(trainer.global_step, 1)
            
            # Format the log message in the same style as original train.py
            import datetime
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            log_msg = (
                f"INFO {timestamp} train_lightning.py:{trainer.global_step} "
                f"step:{step_k}K smpl:{samples_k}K ep:{episode_approx} "
                f"epch:{epoch_approx:.2f} loss:{loss:.3f} grdn:{grad_norm:.3f} "
                f"lr:{lr:.1e} updt_s:{update_time:.3f} data_s:0.000"
            )
            
            # Print to console (rank 0 only in distributed training)
            if trainer.is_global_zero:
                print(log_msg)


class MemoryMonitorCallback(pl.Callback):
    """Callback to monitor and optimize GPU memory usage during training."""
    
    def __init__(self, clear_cache_freq: int = 100):
        super().__init__()
        self.clear_cache_freq = clear_cache_freq
        
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Clear cache periodically and monitor memory usage."""
        # Periodically clear cache to prevent memory fragmentation
        if trainer.global_step % self.clear_cache_freq == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        # Log memory usage on rank 0 every 1000 steps
        if (trainer.global_step % 1000 == 0 and 
            trainer.global_step > 0 and 
            trainer.is_global_zero and 
            torch.cuda.is_available()):
            
            device = torch.cuda.current_device()
            allocated = torch.cuda.memory_allocated(device) / 1024**3  # GB
            cached = torch.cuda.memory_reserved(device) / 1024**3  # GB
            max_allocated = torch.cuda.max_memory_allocated(device) / 1024**3  # GB
            
            print(f"GPU {device} Memory - Allocated: {allocated:.2f}GB, "
                  f"Cached: {cached:.2f}GB, Max: {max_allocated:.2f}GB")
            
    def on_train_epoch_end(self, trainer, pl_module):
        """Clear cache at the end of each epoch."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            import gc
            gc.collect()


class LeRobotCheckpointCallback(pl.Callback):
    """Custom callback to save checkpoints in original train.py format."""
    
    def __init__(self, train_config: "TrainPipelineConfig"):
        super().__init__()
        self.train_config = train_config
        
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Save checkpoint in original format at specified intervals."""
        if not self.train_config.save_checkpoint:
            return
            
        # Check if this is a saving step
        is_saving_step = (
            trainer.global_step > 0 and 
            trainer.global_step % self.train_config.save_freq == 0
        )
        
        if is_saving_step and trainer.is_global_zero:
            from lerobot.common.utils.train_utils import save_checkpoint, get_step_checkpoint_dir
            
            checkpoint_dir = get_step_checkpoint_dir(
                self.train_config.output_dir, 
                self.train_config.steps, 
                trainer.global_step
            )
            
            try:
                save_checkpoint(
                    checkpoint_dir=checkpoint_dir,
                    step=trainer.global_step,
                    cfg=self.train_config,
                    policy=pl_module.policy,
                    optimizer=None,  # We can't easily access Lightning's wrapped optimizer
                    scheduler=None   # We can't easily access Lightning's wrapped scheduler
                )
                
                # Update last checkpoint symlink
                from lerobot.common.utils.train_utils import update_last_checkpoint
                update_last_checkpoint(checkpoint_dir)
                
                print(f"Saved checkpoint at step {trainer.global_step} to {checkpoint_dir}")
                
            except Exception as e:
                print(f"Failed to save checkpoint: {e}")
                # Don't fail training due to checkpoint errors


class LeRobotDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule that uses the exact same logic as original train.py
    """
    
    def __init__(
        self,
        train_config: TrainPipelineConfig,
        **kwargs
    ):
        super().__init__()
        self.train_config = train_config
        
        self.train_dataset = None
        self.val_dataset = None
        
    def setup(self, stage: Optional[str] = None):
        """Setup datasets using the original make_dataset logic with retry mechanism."""
        if stage == "fit" or stage is None:
            max_retries = 3
            retry_delay = 5  # seconds
            
            for attempt in range(max_retries):
                try:
                    # Use the original dataset creation from train.py
                    self.train_dataset = make_dataset(self.train_config)
                    print(f"Dataset setup successful on attempt {attempt + 1}")
                    break
                except Exception as e:
                    print(f"Dataset setup attempt {attempt + 1} failed: {e}")
                    
                    # Handle specific dataset revision/tag error
                    if "RevisionNotFoundError" in str(type(e).__name__) or "must be tagged with a codebase version" in str(e):
                        print(f"Dataset revision/tag error detected: {e}")
                        if hasattr(self.train_config.dataset, 'revision'):
                            print(f"Current dataset revision: {self.train_config.dataset.revision}")
                        
                        # Try to auto-fix the revision issue
                        try:
                            from huggingface_hub import HfApi
                            hub_api = HfApi()
                            # Handle both single repo_id and list of repo_ids
                            repo_ids = self.train_config.dataset.repo_id
                            if isinstance(repo_ids, str):
                                repo_ids = [repo_ids]
                            
                            for repo_id in repo_ids:
                                print(f"Attempting to create tag for dataset: {repo_id}")
                                hub_api.create_tag(repo_id, tag="_version_", repo_type="dataset")
                                print(f"Successfully created tag for {repo_id}")
                        except Exception as tag_error:
                            print(f"Failed to create tag automatically: {tag_error}")
                    
                    if attempt == max_retries - 1:
                        print(f"All {max_retries} dataset setup attempts failed")
                        print(f"Final error: {e}")
                        print(f"Dataset config: {self.train_config.dataset}")
                        raise
                    else:
                        print(f"Retrying in {retry_delay} seconds...")
                        time.sleep(retry_delay)
            # Note: We don't set up val_dataset since we're not using validation during training
    
    def train_dataloader(self):
        """Create training dataloader using the exact same logic as train.py"""
        # This is the exact same logic as in train.py
        from lerobot.common.datasets.sampler import EpisodeAwareSampler
        
        if hasattr(self.train_config.policy, "drop_n_last_frames"):
            shuffle = False
            sampler = EpisodeAwareSampler(
                self.train_dataset.episode_data_index,
                drop_n_last_frames=self.train_config.policy.drop_n_last_frames,
                shuffle=True,
            )
        else:
            shuffle = True
            sampler = None
        
        # Get device for pin_memory setting
        device_type = getattr(self.train_config.policy, 'device', 'cpu')
        pin_memory = device_type != "cpu"
        
        return torch.utils.data.DataLoader(
            self.train_dataset,
            num_workers=self.train_config.num_workers,
            batch_size=self.train_config.batch_size,
            shuffle=shuffle,
            sampler=sampler,
            pin_memory=pin_memory,
            drop_last=False,  # Same as original
        )
    
    # Remove val_dataloader since we don't have validation_step
    # Validation in LeRobot is typically done separately via eval.py


def create_callbacks(config: TrainPipelineConfig) -> list:
    """Create Lightning callbacks."""
    callbacks = []
    
    # Add custom progress logging callback (like original train.py)
    progress_callback = LeRobotProgressCallback(log_freq=config.log_freq)
    callbacks.append(progress_callback)
    
    # Add memory monitoring callback for distributed training
    memory_callback = MemoryMonitorCallback(clear_cache_freq=50)
    callbacks.append(memory_callback)
    
    # Add custom checkpoint callback that saves in original train.py format
    checkpoint_callback = LeRobotCheckpointCallback(train_config=config)
    callbacks.append(checkpoint_callback)
    
    # Model checkpointing (Lightning format - keep for redundancy)
    if config.save_checkpoint:
        policy_name = getattr(config.policy, 'type', 'model')  # Use policy type instead of name
        lightning_checkpoint = ModelCheckpoint(
            dirpath=config.output_dir / "lightning_checkpoints",
            filename=f"{policy_name}-{{step:06d}}-{{train_loss:.3f}}",
            monitor="train_loss",  # Monitor training loss instead of validation loss
            mode="min",
            save_top_k=3,
            save_last=True,
            every_n_train_steps=config.save_freq,
            save_on_train_epoch_end=True
        )
        callbacks.append(lightning_checkpoint)
    
    # Learning rate monitoring
    lr_monitor = LearningRateMonitor(logging_interval="step")
    callbacks.append(lr_monitor)
    
    # Early stopping (optional)
    if hasattr(config, 'early_stopping') and config.early_stopping:
        early_stop = EarlyStopping(
            monitor="val_loss",
            patience=config.early_stopping_patience,
            mode="min",
            verbose=True
        )
        callbacks.append(early_stop)
    
    # Stochastic Weight Averaging (optional)
    if hasattr(config, 'use_swa') and config.use_swa:
        swa = StochasticWeightAveraging(
            swa_lrs=config.swa_lr,
            swa_epoch_start=config.swa_epoch_start
        )
        callbacks.append(swa)
    
    return callbacks


def create_strategy(config) -> Optional[pl.strategies.Strategy]:
    """Create distributed training strategy."""
    strategy = getattr(config, 'strategy', 'ddp')
    
    if strategy == "ddp":
        from datetime import timedelta
        return DDPStrategy(
            find_unused_parameters=False,  # Set to True if needed for PI0
            gradient_as_bucket_view=True,
            static_graph=True,  # Can improve performance if graph doesn't change
            # Memory optimizations for large models
            bucket_cap_mb=25,  # Reduce bucket size to save memory
            broadcast_buffers=False,  # Reduce communication overhead
            ddp_comm_hook=None,  # Use default communication
            # Timeout settings for better stability - increased for large model sync
            timeout=timedelta(hours=3),  # 3 hours timeout for distributed operations (large model sync)
        )
    elif strategy == "deepspeed":
        return DeepSpeedStrategy(
            stage=2,  # ZeRO stage 2 by default
            offload_optimizer=True,
            offload_parameters=True,
            partition_activations=True,  # Save memory by partitioning activations
            cpu_checkpointing=True,  # Use CPU for checkpointing to save GPU memory
            contiguous_gradients=True,  # Reduce memory fragmentation
        )
    elif strategy == "fsdp":
        from pytorch_lightning.strategies import FSDPStrategy
        return FSDPStrategy(
            auto_wrap_policy=True,
            mixed_precision=torch.float16,
            cpu_offload=True,  # Offload to CPU to save GPU memory
            limit_all_gathers=True  # Reduce memory usage during all-gather operations
        )
    else:
        return None


@parser.wrap()
def train_lightning(cfg: TrainPipelineConfig, gpus: int = None, nodes: int = None):
    """Main training function using PyTorch Lightning."""
    
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    cfg.dataset.image_transforms.enable = False
    cfg.dataset.image_transforms.random_order = False
    print(cfg.dataset.image_transforms)



    # Early distributed environment detection and GPU assignment
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    
    # Force specific GPU assignment early to prevent race conditions
    if world_size > 1 and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        logger.info(f"Process {rank} (local_rank={local_rank}) assigned to GPU {local_rank}")
    
    # Optimize tensor operations for A100/V100 GPUs with Tensor Cores
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision('medium')  # Trade-off precision for performance
        
        # Additional memory optimizations for distributed training
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True  # Optimize for consistent input sizes
        
        # Enable memory efficient attention if available
        try:
            torch.backends.cuda.enable_flash_sdp(True)
        except AttributeError:
            pass  # Flash attention not available in this PyTorch version
    
    # Validate configuration first to handle --policy.path
    cfg.validate()
    logger.info(f"Training configuration: {cfg}")
    
    # IMPORTANT: After cfg.validate(), update the optimizer and scheduler to use our updated values
    # The cfg.validate() call sets cfg.optimizer and cfg.scheduler from policy presets
    # We need to override them with our updated configuration values
    if hasattr(cfg, 'use_policy_training_preset') and cfg.use_policy_training_preset:
        # We need to regenerate the optimizer and scheduler configs with updated values
        # This will be done after we update cfg.policy but before creating the policy
        logger.info("Will update optimizer and scheduler configs after policy configuration override")
    
    # Create data module using original train.py logic
    data_module = LeRobotDataModule(train_config=cfg)
    
    # For distributed training, add extra checks and delays for dataset access
    if world_size > 1:
        # Add a small delay based on rank to stagger dataset access
        import time
        delay = rank * 2  # 0, 2, 4, 6, 8, 10, 12, 14 seconds for ranks 0-7
        if delay > 0:
            logger.info(f"Rank {rank} waiting {delay} seconds before dataset setup to avoid race conditions...")
            time.sleep(delay)
        
        logger.info(f"Rank {rank} setting up dataset...")
        data_module.setup("fit")
        dataset_stats = data_module.train_dataset.meta.stats if hasattr(data_module.train_dataset, 'meta') else None
        logger.info(f"Rank {rank} dataset setup completed")
    else:
        # Single process training - setup normally
        data_module.setup("fit")
        dataset_stats = data_module.train_dataset.meta.stats if hasattr(data_module.train_dataset, 'meta') else None
    
    # Safetensors fix for distributed training to prevent CUDA OOM during model loading
    import gc
    
    # Set environment variables for safer distributed training
    original_env_vars = {}
    env_settings = {
        "SAFETENSORS_FAST_GPU": "0",
        "CUDA_LAUNCH_BLOCKING": "1", 
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,max_split_size_mb:512",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        # Additional memory optimization settings
        "TORCH_CUDNN_V8_API_ENABLED": "1",
        "NCCL_AVOID_RECORD_STREAMS": "1",
        # Dataset access optimization
        "HF_HUB_ENABLE_HF_TRANSFER": "0",  # Disable faster downloads to avoid conflicts
        "HF_DATASETS_OFFLINE": "0",  # Ensure online access
    }
    
    for key, value in env_settings.items():
        original_env_vars[key] = os.environ.get(key, "")
        os.environ[key] = value
    
    # Clear CUDA cache and force garbage collection
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        gc.collect()
    
    # Create Lightning model based on policy type
    policy_name = cfg.policy.type.lower()
    
    # Create model config and override cfg.policy BEFORE creating the actual policy
    if policy_name == "pi0":
        model_config = PI0Config()
    elif policy_name == "smolvla":
        model_config = SmolVLAConfig()
    else:
        raise ValueError(f"Unsupported policy type for Lightning training: {cfg.policy.type}")
    
    # Set device properly to avoid warnings
    model_config.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Override Lightning-specific settings with command line arguments
    if gpus is not None:
        model_config.devices = gpus
        logger.info(f"Overriding devices with --gpus argument: {gpus}")
    
    if nodes is not None:
        model_config.num_nodes = nodes
        logger.info(f"Overriding num_nodes with --nodes argument: {nodes}")
    
    # Override specific configuration parameters from model_config to cfg.policy BEFORE policy creation
    cfg.policy.freeze_vision_encoder = model_config.freeze_vision_encoder
    cfg.policy.train_expert_only = model_config.train_expert_only
    cfg.policy.train_state_proj = model_config.train_state_proj
    cfg.policy.optimizer_lr = model_config.optimizer_lr
    cfg.policy.scheduler_decay_lr = model_config.scheduler_decay_lr
    
    # CRITICAL: Update the optimizer and scheduler configs to use the new values
    # Since cfg.validate() already set these from the old policy presets, we need to regenerate them
    if hasattr(cfg, 'use_policy_training_preset') and cfg.use_policy_training_preset:
        logger.info("Updating optimizer and scheduler configs with new parameters...")
        
        # Get the updated optimizer and scheduler presets from the updated policy config
        updated_optimizer_preset = model_config.get_optimizer_preset()
        updated_scheduler_preset = model_config.get_scheduler_preset()
        
        # Override the training config's optimizer and scheduler
        cfg.optimizer = updated_optimizer_preset
        cfg.scheduler = updated_scheduler_preset
        
        logger.info(f"Updated optimizer config: lr={updated_optimizer_preset.lr}")
        logger.info(f"Updated scheduler config: decay_lr={updated_scheduler_preset.decay_lr}")
    
    # Print the updated cfg.policy configuration
    logger.info("Updated cfg.policy configuration (BEFORE policy creation):")
    logger.info(f"  freeze_vision_encoder: {cfg.policy.freeze_vision_encoder}")
    logger.info(f"  train_expert_only: {cfg.policy.train_expert_only}")
    logger.info(f"  train_state_proj: {cfg.policy.train_state_proj}")
    logger.info(f"  optimizer_lr: {cfg.policy.optimizer_lr}")
    logger.info(f"  scheduler_decay_lr: {cfg.policy.scheduler_decay_lr}")
    
    # Print full cfg.policy for debugging
    print("\n=== Full cfg.policy configuration (BEFORE policy creation) ===")
    print(cfg.policy)
    print("=== End cfg.policy configuration ===\n")
    
    # NOW create the policy with the updated configuration
    try:
        # For distributed training, force CPU loading to prevent GPU memory conflicts
        original_device = cfg.policy.device
        
        # Detect if we're in a multi-process setup and force CPU loading
        force_cpu_loading = False
        if (gpus and gpus > 1) or (nodes and nodes > 1):
            force_cpu_loading = True
            cfg.policy.device = "cpu"
            logger.info(f"Forcing CPU loading for distributed training (gpus={gpus}, nodes={nodes})")
        
        # Also check if we're in a distributed environment via environment variables
        if not force_cpu_loading and (os.environ.get("LOCAL_RANK") is not None or 
                                     os.environ.get("RANK") is not None or
                                     os.environ.get("WORLD_SIZE") is not None):
            force_cpu_loading = True
            cfg.policy.device = "cpu"
            logger.info("Detected distributed environment variables, forcing CPU loading")
        
        # Use the standard make_policy factory which handles pretrained loading
        # This will load from pretrained if cfg.policy.pretrained_path is set (via --policy.path)
        
        policy = make_policy(
            cfg=cfg.policy,  # Now this uses the UPDATED cfg.policy values
            env_cfg=cfg.env,
            ds_meta=data_module.train_dataset.meta if hasattr(data_module.train_dataset, 'meta') else None
        )
        
        # Move to target device after successful loading
        if force_cpu_loading and original_device != "cpu" and torch.cuda.is_available():
            logger.info(f"Moving policy from CPU to {original_device}")
            target_device = torch.device(original_device)
            policy = policy.to(target_device)
            cfg.policy.device = original_device
            
            # Clear cache after device transfer
            torch.cuda.empty_cache()
            gc.collect()
            
    finally:
        # Restore original environment variables
        for key, original_value in original_env_vars.items():
            if original_value:
                os.environ[key] = original_value
            else:
                os.environ.pop(key, None)

    # Create Lightning wrapper model
    if policy_name == "pi0":
        model = LightningPI0(
            config=model_config,
            dataset_stats=dataset_stats,
            train_config=cfg,
            pretrained_policy=policy  # Pass the loaded policy
        )
        
    elif policy_name == "smolvla":
        model = LightningSmolVLA(
            config=model_config,
            dataset_stats=dataset_stats,
            train_config=cfg,
            pretrained_policy=policy  # Pass the loaded policy
        )
        
    else:
        raise ValueError(f"Unsupported policy type for Lightning training: {cfg.policy.type}")
    
    # Log whether we loaded from pretrained
    if cfg.policy.pretrained_path:
        logger.info(f"Loaded pretrained policy from: {cfg.policy.pretrained_path}")
    else:
        logger.info("Training policy from scratch")
    
    logger.info(f"Distributed setup: {model_config.devices} GPUs across {model_config.num_nodes} nodes")
    
    # Set random seed for reproducibility
    if cfg.seed is not None:
        pl.seed_everything(cfg.seed, workers=True)
    
    # Create output directory
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create loggers
    loggers = []
    if cfg.wandb.enable and cfg.wandb.project:
        wandb_logger = WandbLogger(
            project=cfg.wandb.project,
            name=cfg.job_name,
            save_dir=cfg.output_dir,
            log_model=True
        )
        loggers.append(wandb_logger)
    
    # TensorBoard logger as fallback
    tb_logger = TensorBoardLogger(
        save_dir=cfg.output_dir,
        name="lightning_logs"
    )
    loggers.append(tb_logger)
    
    # Create callbacks
    callbacks = create_callbacks(cfg)
    
    # Create training strategy using model config
    strategy = create_strategy(model_config)
    
    # Determine number of devices and nodes from model config
    if torch.cuda.is_available():
        default_devices = torch.cuda.device_count()
        accelerator = "gpu"
    else:
        default_devices = os.cpu_count()
        accelerator = "cpu"
    
    # Use model configuration values
    devices = model_config.devices if model_config.devices > 0 else default_devices
    num_nodes = model_config.num_nodes
    
    logger.info(f"Training setup: {devices} devices, {num_nodes} nodes, accelerator: {accelerator}")
    
    # Create trainer
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        num_nodes=num_nodes,
        strategy=strategy,
        max_steps=cfg.steps,
        max_epochs=-1,  # Use steps instead of epochs
        precision=model_config.precision,
        # Note: accumulate_grad_batches is not supported with manual optimization
        # Manual optimization handles gradient accumulation in the update_policy function
        callbacks=callbacks,
        logger=loggers,
        enable_checkpointing=cfg.save_checkpoint,
        log_every_n_steps=cfg.log_freq,
        # Remove validation settings since we don't have validation_step
        # val_check_interval=cfg.eval_freq if cfg.eval_freq > 0 else None,
        # check_val_every_n_epoch=None if cfg.eval_freq > 0 else 1,
        enable_progress_bar=False,  # Disable the detailed progress bar
        enable_model_summary=True,
        profiler="simple",  # Can be changed to "advanced" or "pytorch" for detailed profiling
        detect_anomaly=False,  # Set to True for debugging
        plugins=[SLURMEnvironment(requeue_signal=None)] if os.environ.get("SLURM_JOB_ID") else None,
    )
    
    # Resume from checkpoint if specified
    ckpt_path = None
    if cfg.resume and cfg.checkpoint_path:
        ckpt_path = cfg.checkpoint_path / "last.ckpt"
        if not ckpt_path.exists():
            logger.warning(f"Checkpoint not found at {ckpt_path}, starting from scratch")
            ckpt_path = None
    
    # Start training
    logger.info("Starting Lightning training...")
    trainer.fit(
        model=model,
        datamodule=data_module,
        ckpt_path=ckpt_path
    )
    
    # Ensure all processes finish cleanly
    if world_size > 1:
        logger.info(f"Rank {rank} waiting for all processes to complete...")
        
        # Force output flush before barrier
        import sys
        sys.stdout.flush()
        sys.stderr.flush()
        
        if torch.distributed.is_initialized():
            # Synchronize all processes before cleanup
            try:
                torch.distributed.barrier()
                logger.info(f"Rank {rank} completed barrier synchronization")
            except Exception as e:
                logger.warning(f"Rank {rank} barrier error: {e}")
                # Continue with cleanup even if barrier fails
        
        # Give time for all cleanup messages and ensure output is written
        time.sleep(1)
        logger.info(f"Rank {rank} training script completed")
        
        # Final output flush to ensure all messages are displayed
        import sys
        sys.stdout.flush()
        sys.stderr.flush()
    else:
        logger.info("Training script completed")


if __name__ == "__main__":
    # Parse command line arguments for gpus and nodes before LeRobot parser
    import sys
    
    # Extract our custom arguments
    gpus_arg = None
    nodes_arg = None
    filtered_args = []
    
    i = 0
    while i < len(sys.argv):
        if sys.argv[i] == "--gpus" and i + 1 < len(sys.argv):
            gpus_arg = int(sys.argv[i + 1])
            i += 2  # Skip both --gpus and its value
        elif sys.argv[i] == "--nodes" and i + 1 < len(sys.argv):
            nodes_arg = int(sys.argv[i + 1])
            i += 2  # Skip both --nodes and its value
        else:
            filtered_args.append(sys.argv[i])
            i += 1
    
    # Update sys.argv to remove our custom arguments
    sys.argv = filtered_args
    
    # Set up environment variables for distributed training if specified
    if gpus_arg:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(gpus_arg))
    
    # Configure UCX and NCCL settings based on available network infrastructure
    # Check if InfiniBand is available (common in HPC/cloud environments)
    if os.path.exists("/dev/infiniband") or "ib0" in os.popen("ip link show").read():
        # InfiniBand is available - use it for optimal performance
        os.environ.setdefault("UCX_TLS", "rc,cuda_copy,cuda_ipc,sm")
        os.environ.setdefault("UCX_NET_DEVICES", "ib0")
        os.environ.setdefault("NCCL_IB_DISABLE", "0")  # Enable InfiniBand for NCCL
        os.environ.setdefault("NCCL_SOCKET_IFNAME", "ib0")  # Use InfiniBand interface
    else:
        # Fall back to Ethernet
        os.environ.setdefault("UCX_TLS", "tcp,cuda_copy,cuda_ipc,sm")  # Use available transports
        os.environ.setdefault("UCX_NET_DEVICES", "eth0")  # Specify network device
        os.environ.setdefault("NCCL_IB_DISABLE", "1")  # Disable InfiniBand for NCCL
        os.environ.setdefault("NCCL_SOCKET_IFNAME", "eth0")  # Use Ethernet interface
    
    # NCCL timeout and communication optimizations
    os.environ.setdefault("NCCL_DEBUG", "WARN")  # Reduce NCCL verbosity
    os.environ.setdefault("NCCL_TIMEOUT", "7200")  # Increase timeout to 2 hours (7200 seconds) for large model sync
    os.environ.setdefault("NCCL_BLOCKING_WAIT", "1")  # Use blocking wait for better debugging
    os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")  # Enable async error handling
    os.environ.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "3600")  # PyTorch NCCL heartbeat timeout
    os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")  # PyTorch NCCL blocking wait
    
    # Additional distributed training stability settings
    os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "0")  # Disable blocking for distributed training
    os.environ.setdefault("NCCL_TREE_THRESHOLD", "0")  # Disable tree algorithm for small clusters
    os.environ.setdefault("NCCL_ALGO", "Ring")  # Use ring algorithm for better stability
    
    # Create a wrapper function that includes our arguments
    @parser.wrap()
    def train_lightning_main(cfg: TrainPipelineConfig):
        return train_lightning(cfg, gpus=gpus_arg, nodes=nodes_arg)
    
    # Call the main training function
    train_lightning_main()
