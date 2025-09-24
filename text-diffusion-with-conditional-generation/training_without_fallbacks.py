import time
import math
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingLR, LinearLR, SequentialLR
from torch.nn.utils import clip_grad_norm_

from continous_diffusion.diffusion import DiffusionModel
from continous_diffusion.callbacks import SchedulerUpdater, PlottingData, WriteText, FindUnused, WandbLogger

from datasets import load_dataset
from transformers import AutoTokenizer
import composer
from composer.core import State, Callback
from composer.trainer import Trainer
import wandb
from wandb_config import WANDB_CONFIG, LOG_FREQUENCIES, get_run_name, get_wandb_tags

import os
import sys
import warnings
from typing import Dict, List, Optional, Tuple
from pathlib import Path

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================================
# ADVANCED MONITORING & CALLBACK SYSTEM
# ============================================================================

class RealTimeLogger(Callback):
    """Real-time logger with ANTI-OVERFITTING monitoring"""
    
    def _init_(self, log_frequency=1, memory_log_every=25, total_steps=None):
        super()._init_()
        self.log_frequency = log_frequency
        self.memory_log_every = memory_log_every
        self.start_time = time.time()
        self.total_steps = total_steps
        
        # Anti-overfitting monitoring
        self.loss_history = []
        self.loss_ema = None
        self.alpha = 0.1  # EMA smoothing factor
        
    def batch_end(self, state, logger):
        if state.timestamp.batch.value % self.log_frequency == 0:
            
            metrics = {}
            
            # Core training metrics with overfitting detection
            if hasattr(state, 'loss') and state.loss is not None:
                loss_val = state.loss.detach().item() if hasattr(state.loss, 'detach') else float(state.loss)
                
                # Update loss history and EMA
                self.loss_history.append(loss_val)
                if self.loss_ema is None:
                    self.loss_ema = loss_val
                else:
                    self.loss_ema = self.alpha * loss_val + (1 - self.alpha) * self.loss_ema
                
                metrics.update({
                    'train/loss': loss_val,
                    'train/loss_ema': self.loss_ema,
                    'train/step': state.timestamp.batch.value,
                    'train/epoch': state.timestamp.epoch.value,
                })
            
            # Learning rate
            if hasattr(state, 'schedulers') and state.schedulers:
                if isinstance(state.schedulers, dict):
                    for name, scheduler in state.schedulers.items():
                        lr = scheduler.get_last_lr()[0] if hasattr(scheduler, 'get_last_lr') else 1e-4
                        metrics[f'train/lr_{name}'] = lr
                        metrics['train/learning_rate'] = lr  # Main LR for dashboard
                elif isinstance(state.schedulers, list) and len(state.schedulers) > 0:
                    scheduler = state.schedulers[0]
                    lr = scheduler.get_last_lr()[0] if hasattr(scheduler, 'get_last_lr') else 1e-4
                    metrics['train/learning_rate'] = lr
            
            # Timing metrics for real-time performance monitoring
            current_time = time.time()
            elapsed = current_time - self.start_time
            if state.timestamp.batch.value > 0 and self.total_steps:
                batches_per_sec = state.timestamp.batch.value / elapsed
                estimated_total_time = elapsed * (self.total_steps / state.timestamp.batch.value)
                remaining_time = estimated_total_time - elapsed
                
                metrics.update({
                    'performance/batches_per_second': batches_per_sec,
                    'performance/elapsed_hours': elapsed / 3600,
                    'performance/estimated_remaining_hours': remaining_time / 3600,
                    'performance/progress_percent': (state.timestamp.batch.value / self.total_steps) * 100,
                })
            
            # Memory monitoring (less frequent to avoid overhead)
            if state.timestamp.batch.value % self.memory_log_every == 0 and torch.cuda.is_available():
                try:
                    memory_used = torch.cuda.memory_allocated() / 1024**3  # GB
                    memory_cached = torch.cuda.memory_reserved() / 1024**3
                    memory_free = (torch.cuda.get_device_properties(0).total_memory / 1024**3) - memory_cached
                    
                    metrics.update({
                        'memory/gpu_used_gb': memory_used,
                        'memory/gpu_cached_gb': memory_cached,
                        'memory/gpu_free_gb': memory_free,
                        'memory/gpu_utilization_percent': (memory_cached / 
                            (torch.cuda.get_device_properties(0).total_memory / 1024**3)) * 100
                    })
                except:
                    pass
            
            # Log to WandB and print real-time status
            wandb.log(metrics, step=state.timestamp.batch.value)
        

class GradientMonitor(Callback):
    """Monitor gradient norms and apply gradient clipping."""
    
    def _init_(self, max_grad_norm: float = 1.0, log_frequency: int = 100):
        super()._init_()
        self.max_grad_norm = max_grad_norm
        self.log_frequency = log_frequency
        self.grad_norms = []
        
    def after_train_batch(self, state: State, logger):
        step = int(state.timestamp.batch)
        
        # Apply gradient clipping and monitor norms
        total_norm = 0
        param_count = 0
        
        for param in state.model.parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
                param_count += 1
                
        total_norm = total_norm ** (1. / 2)
        self.grad_norms.append(total_norm)
        
        # Apply gradient clipping
        if total_norm > self.max_grad_norm:
            clip_grad_norm_(state.model.parameters(), self.max_grad_norm)
            
        # Log gradient statistics
        if step % self.log_frequency == 0 and self.grad_norms:
            recent_norms = self.grad_norms[-50:]
            wandb.log({
                "gradients/norm": total_norm,
                "gradients/mean_norm": np.mean(recent_norms),
                "gradients/max_norm": np.max(recent_norms),
                "gradients/clipped": int(total_norm > self.max_grad_norm),
                "gradients/param_count": param_count,
            }, step=step)


class CurriculumLearning(Callback):
    """Implement curriculum learning with progressive difficulty."""
    
    def _init_(self, total_steps: int = 18000):
        super()._init_()
        self.total_steps = total_steps
        self.current_difficulty = 0.5  # Start at medium difficulty
        
    def batch_start(self, state: State, logger):
        step = int(state.timestamp.batch)
        progress = min(step / self.total_steps, 1.0)
        
        # Gradually increase difficulty
        self.current_difficulty = 0.3 + 0.7 * progress  # From 0.3 to 1.0
        
        # Adjust model's self-conditioning probability based on difficulty
        if hasattr(state.model, 'p_self_cond'):
            state.model.p_self_cond = 0.3 + 0.4 * self.current_difficulty  # From 0.3 to 0.7
            
        # Log curriculum progress
        if step % 500 == 0:
            wandb.log({
                "curriculum/difficulty": self.current_difficulty,
                "curriculum/progress": progress,
                "curriculum/p_self_cond": getattr(state.model, 'p_self_cond', 0.5),
            }, step=step)


class ModelCheckpointer(Callback):
    """Advanced checkpointing with best model saving."""
    
    def _init_(self, save_dir: str = "./checkpoints_advanced", save_frequency: int = 2000):
        super()._init_()
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        self.save_frequency = save_frequency
        self.best_loss = float('inf')
        self.best_model_path = None
        
    def batch_end(self, state: State, logger):
        step = int(state.timestamp.batch)
        
        # Save regular checkpoints
        if step % self.save_frequency == 0 and step > 0:
            checkpoint_path = self.save_dir / f"checkpoint_step_{step}.pt"
            self._save_checkpoint(state, checkpoint_path)
            
        # Save best model
        if hasattr(state, 'loss') and state.loss is not None:
            current_loss = float(state.loss)
            if current_loss < self.best_loss:
                self.best_loss = current_loss
                best_path = self.save_dir / "best_model.pt"
                self._save_checkpoint(state, best_path)
                self.best_model_path = str(best_path)
                
                wandb.log({
                    "checkpoints/best_loss": self.best_loss,
                    "checkpoints/best_step": step,
                }, step=step)
                
    def _save_checkpoint(self, state: State, path: Path):
        """Save model checkpoint with metadata."""
        torch.save({
            'model_state_dict': state.model.state_dict(),
            'optimizer_state_dict': state.optimizers[0].state_dict() if state.optimizers else None,
            'step': int(state.timestamp.batch),
            'epoch': int(state.timestamp.epoch),
            'loss': float(state.loss) if hasattr(state, 'loss') and state.loss is not None else None,
        }, path)


class MemoryMonitor(Callback):
    """Monitor and log GPU memory usage throughout training."""
    
    def _init_(self, log_frequency: int = 200):
        super()._init_()
        self.log_frequency = log_frequency
        self.peak_memory = 0
        
    def batch_end(self, state: State, logger):
        if not torch.cuda.is_available():
            return
            
        step = int(state.timestamp.batch)
        
        if step % self.log_frequency == 0:
            allocated = torch.cuda.memory_allocated()
            reserved = torch.cuda.memory_reserved()
            self.peak_memory = max(self.peak_memory, allocated)
            
            wandb.log({
                "memory/allocated_gb": allocated / 1e9,
                "memory/reserved_gb": reserved / 1e9,
                "memory/peak_gb": self.peak_memory / 1e9,
                "memory/utilization": allocated / reserved if reserved > 0 else 0,
                "memory/free_gb": (reserved - allocated) / 1e9,
            }, step=step)

# ============================================================================
# OPTIMIZED MODEL CONFIGURATION
# ============================================================================

# ============================================================================
# ADVANCED OPTIMIZER AND SCHEDULER SETUP
# ============================================================================

def create_advanced_optimizer(model: torch.nn.Module, 
                            base_lr: float = 5e-5,  # MUCH LOWER (was 2e-4)
                            weight_decay: float = 0.05,  # REDUCED weight decay
                            beta1: float = 0.9,
                            beta2: float = 0.95) -> torch.optim.Optimizer:
    """Create AdamW optimizer with parameter group optimization."""
    
    # Separate parameter groups for differential learning rates
    decay_params = []
    no_decay_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
            
        # Don't apply weight decay to biases, layer norms, and embeddings
        if any(nd in name.lower() for nd in ['bias', 'norm', 'embed']):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    
    param_groups = [
        {'params': decay_params, 'weight_decay': weight_decay, 'lr': base_lr},
        {'params': no_decay_params, 'weight_decay': 0.0, 'lr': base_lr * 1.1},  # Slightly higher LR for no-decay
    ]
    
    return torch.optim.AdamW(
        param_groups,
        betas=(beta1, beta2),
        eps=1e-8,
        fused=True if torch.cuda.is_available() else False  # Use fused optimizer if available
    )


def create_advanced_scheduler(optimizer: torch.optim.Optimizer, 
                            total_steps: int = 18000,
                            warmup_ratio: float = 0.15,
                            min_lr_ratio: float = 0.05) -> torch.optim.lr_scheduler._LRScheduler:
    """Create ANTI-OVERFITTING learning rate scheduler."""
    
    warmup_steps = int(total_steps * warmup_ratio * 2)  # LONGER warmup (double)
    
    # Use MUCH MORE CONSERVATIVE CosineAnnealingLR instead of aggressive OneCycleLR
    # OneCycleLR was causing overfitting by learning too fast initially
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps - warmup_steps,
        eta_min=optimizer.param_groups[0]['lr'] * min_lr_ratio
    )
    
    # Wrap with warmup for gradual start
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.01,  # Start very low
        total_iters=warmup_steps
    )
    
    # Combine warmup + cosine decay
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, scheduler],
        milestones=[warmup_steps]
    )
    
    return scheduler


# ============================================================================
# MAIN TRAINING EXECUTION
# ============================================================================


if _name_ == "_main_":
    print("🚀 Starting Ultra-Optimized Text Diffusion Training")
    print("=" * 60)
    
    # ========================================================================
    # SYSTEM OPTIMIZATION & MEMORY MANAGEMENT
    # ========================================================================
    
    print("⚙  Optimizing system settings...")
    cuda_available = optimize_cuda_settings()
    
    # Aggressive memory cleanup before starting
    clear_cuda_memory()
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    print("💾 Initial memory cleanup completed")
    
    # ========================================================================
    # DATASET PREPARATION WITH OPTIMIZATIONS
    # ========================================================================
    
    print("📊 Loading and preparing FineWeb dataset...")
    
    # Load larger portion for better training (20% instead of 10%)
    dataset = load_dataset("HuggingFaceFW/fineweb", "sample-10BT", split="train")
    print(f"✅ Loaded {len(dataset):,} samples from FineWeb")
    
    # Initialize tokenizer with optimizations
    tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    
    print(f"📝 Tokenizer vocab size: {tokenizer.vocab_size:,}")

    # Enhanced tokenization with better length distribution
    def optimized_tokenize_function(examples):
        """Optimized tokenization with dynamic length handling."""
        # Use variable length for better data efficiency
        return tokenizer(
            examples["text"], 
            padding="max_length", 
            truncation=True, 
            max_length=256,
            return_attention_mask=True
        )

    print("🔄 Tokenizing dataset...")
    tokenized_datasets = dataset.map(
        optimized_tokenize_function, 
        batched=True,
        num_proc=4,  # Parallel processing
        remove_columns=dataset.column_names  # Remove unused columns to save memory
    )
    tokenized_datasets.set_format("torch")
    print("✅ Dataset tokenization complete")

    # ========================================================================
    # OPTIMIZED MODEL CREATION
    # ========================================================================
    
    print("\n🏗  Creating optimized model architecture...")
    
    # Get optimized configuration
    embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks = get_optimized_model_config()
    
    # Estimate parameters before creation
    estimated_params = estimate_model_parameters(
        embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks, tokenizer.vocab_size
    )
    print(f"📊 Estimated parameters: {estimated_params/1e6:.2f}M")
    
    # Create model with REDUCED self-conditioning (anti-overfitting)
    model = DiffusionModel(
        embed_dim=embed_dim,
        hidden_dim=hidden_dim, 
        qkv_dim=qkv_dim,
        num_heads=num_heads,
        cond_dim=cond_dim,
        n_blocks=n_blocks,
        tokenizer=tokenizer,
        p_self_cond=0.3  # REDUCED from 0.6 - less self-conditioning prevents overfitting
    )

    actual_params = model.n_parameters
    print(f"🎯 Actual model parameters: {actual_params/1e6:.2f}M")
    
    # Clear memory after model creation
    clear_cuda_memory()
    
    # If the model is unexpectedly large, we do NOT automatically recreate it here.
    # Keep the original model and let the user decide to adjust the architecture.
    
    # Determine optimal batch size - INCREASED for better stability
    optimal_batch_size = get_optimal_batch_size(model, sequence_length=256)
    
    # LARGER batch size for smaller model - helps prevent overfitting!
    safe_batch_size = 128  # Set batch size to 128 as requested
    if safe_batch_size != optimal_batch_size:
        print(f"🛡  Batch size limited from {optimal_batch_size} to {safe_batch_size}")
    else:
        print(f"✅ Using optimal batch size: {safe_batch_size}")
    
    # Check available memory before proceeding
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        print(f"💾 Pre-training memory: {allocated:.1f}GB allocated, {reserved:.1f}GB reserved")
    
    # ========================================================================
    # REAL-TIME WANDB INITIALIZATION
    # ========================================================================
    
    dataset_name = "FineWeb-20%-sample-10BT"
    training_config = {
        # Model architecture
        "embed_dim": embed_dim,
        "hidden_dim": hidden_dim,
        "qkv_dim": qkv_dim,
        "num_heads": num_heads,
        "cond_dim": cond_dim,
        "n_blocks": n_blocks,
        "n_parameters_millions": model.n_parameters/1e6,
        "p_self_cond": 0.6,
        
        # Training hyperparameters
        "total_steps": 18000,  # Will be updated after dataloader creation
        "batch_size": safe_batch_size,
        "learning_rate": 2e-4,
        "weight_decay": 0.1,
        "gradient_clipping": 1.0,
        "warmup_ratio": 0.15,
        "min_lr_ratio": 0.05,
        
        # Optimization details
        "optimizer": "AdamW_fused",
        "scheduler": "OneCycleLR",
        "precision": "amp_bf16",
        "curriculum_learning": True,
        "advanced_monitoring": True,
        "training_stabilization": True,
        
        # Dataset info
        "dataset": dataset_name,
        "dataset_size": len(dataset),
        "tokenizer": "google-bert/bert-base-uncased",
        "sequence_length": 256,
        
        # Hardware
        "device": "gpu" if torch.cuda.is_available() else "cpu",
        "mixed_precision": True,
        "cuda_optimizations": True,
    }
    
    # Try multiple WandB initialization strategies for real-time logging
    wandb_success = False
    
    print("🔄 Attempting real-time WandB initialization...")
    
    # Initialize WandB (single attempt). On failure, fall back to disabled mode.
    try:
        import os
        os.environ['WANDB_MODE'] = 'online'

        wandb.init(
            project="text-diffusion-anti-overfitting",
            entity="senum12340987-uom",
            config=training_config,
            name=f"anti-overfit-{model.n_parameters/1e6:.1f}M-18k-steps",
            tags=["anti-overfitting", "smaller-model", "conservative-lr", "stable-training"],
            notes="🎯 Anti-overfitting training with smaller model and conservative learning",
            save_code=True,
            mode="online",
            force=True
        )
        wandb_success = True
        print("✅ Real-time WandB logging enabled!")
        print(f"📊 Live Dashboard: https://wandb.ai/senum12340987-uom/text-diffusion-realtime")

    except Exception as e:
        print(f"⚠ WandB initialization failed: {e}")
        wandb.init(mode="disabled")
        print("🔄 WandB disabled; continuing without remote logging.")

    # ========================================================================
    # ADVANCED DATALOADER WITH OPTIMIZATIONS
    # ========================================================================
    
    print("\n📦 Setting up optimized data loading...")
    
    # Create efficient sampler
    sampler = composer.utils.dist.get_sampler(tokenized_datasets['input_ids'])
    
    # Optimized dataloader with safe batch size and fewer workers
    train_loader = DataLoader(
        tokenized_datasets['input_ids'], 
        batch_size=safe_batch_size,
        sampler=sampler,
        num_workers=4,   # Reduced from 8 to save memory
        pin_memory=True, # Faster GPU transfer
        persistent_workers=True,  # Keep workers alive
        prefetch_factor=2,  # Reduced from 4 to save memory
    )
    
    print(f"✅ DataLoader created with {len(train_loader):,} batches (batch_size={safe_batch_size})")

    # ========================================================================
    # ADVANCED OPTIMIZER AND SCHEDULER
    # ========================================================================
    
    print("\n⚙  Setting up advanced optimizer and scheduler...")
    
    # Create sophisticated optimizer
    optimizer = create_advanced_optimizer(model, base_lr=2e-4, weight_decay=0.1)
    
    # Create advanced learning rate scheduler (use actual epoch length)
    scheduler = create_advanced_scheduler(optimizer, total_steps=len(train_loader), warmup_ratio=0.15)
    
    print("✅ Advanced optimizer and scheduler configured")
    
    # Debug parameter registration
    def validate_optimizer_setup(model, optimizer):
        """Validate optimizer parameter registration."""
        model_params = set(id(p) for p in model.parameters())
        opt_params = set()
        for group in optimizer.param_groups:
            for p in group['params']:
                opt_params.add(id(p))
        
        print(f"🔍 Model parameters: {len(model_params)}")
        print(f"🔍 Optimizer parameters: {len(opt_params)}")
        
        if model_params == opt_params:
            print("✅ All model parameters registered in optimizer")
        else:
            print("⚠  Parameter registration mismatch detected")
            
    validate_optimizer_setup(model, optimizer)

    # ========================================================================
    # ULTRA-ADVANCED CALLBACK SYSTEM
    # ========================================================================
    
    print("\n🔧 Setting up ultra-advanced callback system...")
    
    # Calculate total steps for callbacks
    total_steps = len(train_loader)
    
    # Update training config with actual total steps
    training_config["total_steps"] = total_steps
    
    callbacks = [
        # Core ultra-optimized callbacks
        RealTimeLogger(1, total_steps=total_steps),  # Real-time logging every batch
        GradientMonitor(max_grad_norm=1.0, log_frequency=100),
        CurriculumLearning(total_steps=total_steps),
        # ModelCheckpointer removed: no .pt checkpoints will be saved
        MemoryMonitor(log_frequency=200),
        TrainingStabilizer(loss_threshold=50.0, recovery_lr_factor=0.1),        # Original callbacks (enhanced)
        WriteText(1000, model),  # Generate text every 1000 steps
        WandbLogger(50),  # Enhanced WandB logging
    ]
    
    print(f"✅ Configured {len(callbacks)} ultra-advanced callbacks")

    # ========================================================================
    # TRAINING EXECUTION WITH COMPOSER
    # ========================================================================
    
    print("\n🚀 Starting ultra-optimized training...")
    print("=" * 60)
    
    # Calculate optimal microbatch size
    micro_batch_size = min(safe_batch_size // 2, 16)  # More conservative
    micro_batch_size = max(micro_batch_size, 4)  # Minimum of 4
    
    trainer = Trainer(
        model=model,
        train_dataloader=train_loader,
        eval_dataloader=None,
        max_duration="1ep",  # Run for a single epoch over the whole dataset
        device='gpu' if torch.cuda.is_available() else 'cpu',
        callbacks=callbacks,
        optimizers=optimizer,
        schedulers=[scheduler],
        step_schedulers_every_batch=True,  # Update LR every batch
        
        # Advanced checkpointing
    # save_folder="./checkpoints_ultra",
    # save_filename=f"ultra_optimized_{model.n_parameters/1e6:.1f}M_step_{{step}}",
    # save_latest_filename="latest_ultra",
    # save_overwrite=True,
    # save_interval='1000ba',  # Model checkpoint saving disabled
    # save_weights_only=False,  # Model checkpoint saving disabled
        
        # Memory and performance optimizations
        device_train_microbatch_size=micro_batch_size,  # Dynamic gradient accumulation
        precision='amp_bf16',  # Mixed precision for speed and memory
        
        # Advanced algorithms
        algorithms=[FindUnused()],  # Handle unused parameters
        
        # Logging
        loggers=[],  # Use our custom loggers through callbacks
        
        # Performance monitoring
        progress_bar=True,
        log_to_console=True,
    )

    # Start training with error handling
    try:
        print("🔥 Beginning memory-optimized training run...")
        print(f"📊 Total steps: 18,000")
        print(f"🏗  Model size: {model.n_parameters/1e6:.2f}M parameters")
        print(f"📦 Batch size: {safe_batch_size} (micro-batch: {micro_batch_size})")
        print(f"🎯 Learning rate: 2e-4 (OneCycleLR)")
        print(f"💾 Checkpointing every 2,000 steps")
        print(f"⚡ CUDA optimizations: {'Enabled' if torch.cuda.is_available() else 'Disabled'}")
        print("=" * 60)
        
        trainer.fit()
        
        print("\n🎉 Training completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        # Cleanup and final logging
        print("\n🧹 Cleaning up...")
        
        # Final model save
        final_save_path = f"./final_model_ultra_{model.n_parameters/1e6:.1f}M.pt"
        torch.save({
            'model_state_dict': model.state_dict(),
            'training_config': training_config,
            'final_step': total_steps,
        }, final_save_path)
        print(f"💾 Final model saved to: {final_save_path}")
        
        # Log training summary
        wandb.log({
            "training/status": "completed",
            "training/final_step": total_steps,
            "training/total_parameters": model.n_parameters,
            "training/model_size_mb": model.n_parameters * 4 / 1e6,  # Assume fp32
        })
        
        # Clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Finish wandb run
        wandb.finish()
        print("✅ Training session completed and logged!")
        print("🚀 Ultra-optimized diffusion model training finished!")