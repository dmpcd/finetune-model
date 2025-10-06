"""
🚀 ULTRA-OPTIMIZED WEIGHTS & BIASES CONFIGURATION 🚀
==================================================
Advanced configuration for comprehensive training monitoring and logging.
"""

# Enhanced wandb configuration for ultra-optimized training
WANDB_CONFIG = {
    "project": "text-diffusion-wikitext",  # Updated project name for WikiText
    "entity": "senum12340987-uom",  # Explicitly set entity
    "tags": ["text-diffusion", "ultra-optimized", "18k-steps", "curriculum-learning", "WikiText"],
    "notes": "🚀 Ultra-optimized text diffusion training with advanced monitoring, curriculum learning, and comprehensive metrics tracking",
    "save_code": True,  # Save the code that's running
}

# Enhanced logging frequencies for comprehensive monitoring
LOG_FREQUENCIES = {
    "wandb_log_frequency": 50,        # Log metrics every 50 batches (more frequent)
    "plot_frequency": 500,            # Generate plots every 500 batches  
    "scheduler_update_frequency": 500, # Update noise schedule every 500 batches (further reduced for smoothness)
    "text_generation_frequency": 1000, # Generate sample text every 1000 batches (more frequent)
    "gradient_monitoring": 100,       # Monitor gradients every 100 batches
    "memory_monitoring": 200,         # Monitor memory usage every 200 batches
    "curriculum_update": 100,         # Update curriculum difficulty every 100 batches
}

def get_run_name(model_params_millions, additional_info="18k-ultra"):
    """Generate an ultra-descriptive run name with timestamp."""
    import datetime
    timestamp = datetime.datetime.now().strftime("%m%d_%H%M")
    base_name = f"ultra-{model_params_millions:.1f}M-{additional_info}-{timestamp}"
    return base_name

def get_wandb_tags(dataset_name="WikiText", additional_tags=None):
    """Get comprehensive tags for the wandb run."""
    base_tags = [
        "text-diffusion", 
        "ultra-optimized", 
        "conditional-generation", 
        dataset_name.lower(),
        "18k-steps",
        "curriculum-learning",
        "advanced-monitoring",
        "onecycle-lr",
        "gradient-clipping",
        "mixed-precision"
    ]
    if additional_tags:
        base_tags.extend(additional_tags)
    return base_tags

# Advanced logging configuration for different metrics
METRIC_GROUPS = {
    "training": {
        "loss/current", "loss/mean_100", "loss/std_100", "loss/best", 
        "loss/improvement_ratio", "train/learning_rate", "train/epoch", "train/step"
    },
    "performance": {
        "throughput/tokens_per_sec", "throughput/batches_per_sec", 
        "throughput/mean_batch_time", "throughput/batch_time_std"
    },
    "gradients": {
        "gradients/norm", "gradients/mean_norm", "gradients/max_norm", 
        "gradients/clipped", "gradients/param_count"
    },
    "memory": {
        "memory/allocated_gb", "memory/reserved_gb", "memory/utilization"
    },
    "stability": {
        "stability/loss_volatility", "stability/patience_counter"
    },
    "curriculum": {
        "curriculum/difficulty", "curriculum/progress", "curriculum/p_self_cond"
    },
    "lr_schedule": {
        "lr/trend_slope", "lr/warmup_progress", "lr/cycle_position"
    }
}

# WandB sweep configuration for hyperparameter optimization (optional)
SWEEP_CONFIG = {
    "method": "bayes",
    "metric": {"name": "loss/best", "goal": "minimize"},
    "parameters": {
        "learning_rate": {"values": [1e-4, 1.5e-4, 2e-4, 2.5e-4, 3e-4]},
        "weight_decay": {"values": [0.05, 0.1, 0.15, 0.2]},
        "warmup_ratio": {"values": [0.1, 0.15, 0.2]},
        "gradient_clip": {"values": [0.5, 1.0, 1.5]},
        "p_self_cond": {"values": [0.5, 0.6, 0.7]},
    }
}

def setup_wandb_alerts():
    """Setup WandB alerts for important training events."""
    alerts_config = {
        "high_loss": {
            "condition": "loss/current > 10.0",
            "message": "🚨 Loss spike detected! Current loss > 10.0"
        },
        "gradient_explosion": {
            "condition": "gradients/norm > 10.0", 
            "message": "💥 Gradient explosion detected! Norm > 10.0"
        },
        "memory_warning": {
            "condition": "memory/utilization > 0.95",
            "message": "⚠️ High memory usage! Utilization > 95%"
        },
        "training_stall": {
            "condition": "stability/patience_counter > 1000",
            "message": "🐌 Training may have stalled. No improvement for 1000+ steps"
        }
    }
    return alerts_config
