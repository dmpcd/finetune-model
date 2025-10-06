#!/usr/bin/env python3
"""
CORRECTED Instruction Finetuning script for Text Diffusion model using LoRA.
Fixed to work with your actual DiffusionModel architecture.
"""

import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LinearLR, SequentialLR, CosineAnnealingLR

from continous_diffusion.diffusion import DiffusionModel
from continous_diffusion.lora import (
    apply_lora_to_model, 
    INSTRUCTION_LORA_CONFIG,
    print_lora_info,
    count_trainable_params
)
from continous_diffusion.callbacks import SchedulerUpdater, PlottingData, WriteText, FindUnused, WandbLogger

from datasets import load_dataset
from transformers import AutoTokenizer
import composer
from composer.loggers import WandBLogger
from composer.algorithms import GradientClipping
import wandb
from wandb_config import WANDB_CONFIG, LOG_FREQUENCIES, get_run_name, get_wandb_tags

import os
import sys
import argparse
from typing import Dict, Any
import json


def load_instruction_dataset(dataset_name: str = "tatsu-lab/alpaca", max_samples: int = None):
    """
    Load and prepare instruction-following dataset with SIMPLE formatting.
    Uses standard instruction format without complex special tokens.
    """
    print(f"Loading instruction dataset: {dataset_name}")
    
    if dataset_name == "tatsu-lab/alpaca":
        dataset = load_dataset("tatsu-lab/alpaca")['train']
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))
            
        def format_alpaca_simple(example):
            """
            Simple format that works with your existing tokenizer.
            """
            instruction = example['instruction'].strip()
            inp = example.get('input', '').strip()
            output = example['output'].strip()
            
            # Simple format without special tokens that might break
            if inp:
                text = f"### Instruction:\n{instruction}\n\n### Input:\n{inp}\n\n### Response:\n{output}"
            else:
                text = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
            
            return {"text": text}
            
        dataset = dataset.map(format_alpaca_simple)
        
    elif dataset_name == "databricks/databricks-dolly-15k":
        dataset = load_dataset("databricks/databricks-dolly-15k")['train']
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))
            
        def format_dolly_simple(example):
            instruction = example['instruction'].strip()
            context = example.get('context', '').strip()
            response = example['response'].strip()
            
            if context:
                text = f"### Instruction:\n{instruction}\n\n### Context:\n{context}\n\n### Response:\n{response}"
            else:
                text = f"### Instruction:\n{instruction}\n\n### Response:\n{response}"
            
            return {"text": text}
            
        dataset = dataset.map(format_dolly_simple)
        
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    
    print(f"✅ Loaded {len(dataset)} instruction examples")
    
    # Print sample for verification
    print("\nSample formatted example:")
    sample_text = dataset[0]['text']
    print("-" * 50)
    print(sample_text[:400] + "..." if len(sample_text) > 400 else sample_text)
    print("-" * 50)
    
    return dataset


def setup_lora_model(model, lora_config: Dict[str, Dict[str, Any]]):
    """
    Apply LoRA to the model based on configuration.
    """
    print("Applying LoRA adaptation...")
    original_params = count_trainable_params(model)
    
    # Apply LoRA to different components
    for component_name, config in lora_config.items():
        print(f"Applying LoRA to {component_name} layers (rank={config['rank']})...")
        model = apply_lora_to_model(
            model,
            target_modules=config["target_modules"],
            rank=config["rank"],
            alpha=config["alpha"],
            dropout=config["dropout"]
        )
    
    print_lora_info(model, original_params)
    return model


def main():
    parser = argparse.ArgumentParser(description="CORRECTED instruction finetune text diffusion model with LoRA")
    parser.add_argument("--gpu", type=str, default="0", help="GPU to use")
    parser.add_argument("--dataset", type=str, default="tatsu-lab/alpaca", help="Instruction dataset to use")
    parser.add_argument("--max_samples", type=int, default=None, help="Maximum number of samples to use")
    parser.add_argument("--learning_rate", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--lora_rank", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=float, default=16.0, help="LoRA alpha")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay for regularization")
    
    # Hardcoded configuration - modify these as needed
    CHECKPOINT_PATH = "./checkpoints_lr1e-4_fineweb/it010000_0f_1epoch460.19M.pt"
    BATCH_SIZE = 32
    EPOCHS = 3
    OUTPUT_DIR = "./finetune_LORA_checkpoint/"
    
    args = parser.parse_args()
    
    # Set CUDA device
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"🚀 Starting CORRECTED instruction finetuning")
    print(f"Using device: {device} (GPU {args.gpu})")
    print(f"Loading checkpoint: {CHECKPOINT_PATH}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Output directory: {OUTPUT_DIR}")
    
    # Validate checkpoint exists
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"❌ Checkpoint file not found: {CHECKPOINT_PATH}")
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")
    
    # Setup standard tokenizer (no special tokens)
    tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    
    print(f"Using standard tokenizer with vocab size: {tokenizer.vocab_size}")
    
    # Load instruction dataset
    dataset = load_instruction_dataset(args.dataset, args.max_samples)
    
    def tokenize_function(examples):
        """
        Standard tokenization function.
        """
        tokenized = tokenizer(
            examples["text"], 
            padding="max_length", 
            truncation=True, 
            max_length=512,
            return_tensors=None
        )
        return tokenized
    
    print("Tokenizing dataset...")
    tokenized_datasets = dataset.map(tokenize_function, batched=True, remove_columns=dataset.column_names)
    tokenized_datasets.set_format("torch")
    
    # Create model with same architecture as training
    embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks = 512, 2048, 512, 8, 128, 10
    model = DiffusionModel(embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks, tokenizer, p_self_cond=0.5)
    
    print(f"Model parameters: {model.n_parameters/1e6:.2f}M")
    
    # Load pretrained weights
    print("🔄 Loading pretrained checkpoint...")
    try:
        checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
        if 'state' in checkpoint:
            model.load_state_dict(checkpoint['state']['model'])
        else:
            model.load_state_dict(checkpoint)
        print("✅ Loaded pretrained checkpoint successfully")
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        raise e
    
    # Apply LoRA configuration
    lora_config = INSTRUCTION_LORA_CONFIG.copy()
    for component in lora_config:
        lora_config[component]["rank"] = args.lora_rank
        lora_config[component]["alpha"] = args.lora_alpha
    
    model = setup_lora_model(model, lora_config)
    
    # Setup training
    sampler = composer.utils.dist.get_sampler(tokenized_datasets)
    train_loader = DataLoader(tokenized_datasets, batch_size=BATCH_SIZE, sampler=sampler)
    
    # Optimizer - only for LoRA parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in trainable_params):,}")
    
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=args.weight_decay
    )
    
    # Learning rate scheduler
    iters_per_epoch = len(train_loader)
    n_iters = iters_per_epoch * EPOCHS
    warmup_iters = int(n_iters * 0.1)
    
    warmup_scheduler = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_iters)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=n_iters - warmup_iters, eta_min=args.learning_rate * 0.1)
    lr_scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_iters])
    
    # Initialize Wandb
    try:
        wandb.init(
            project="text-diffusion-instruction-corrected",
            entity=WANDB_CONFIG["entity"],
            config={
                "model_params": {
                    "embed_dim": embed_dim,
                    "hidden_dim": hidden_dim,
                    "qkv_dim": qkv_dim,
                    "num_heads": num_heads,
                    "cond_dim": cond_dim,
                    "n_blocks": n_blocks,
                    "total_parameters": model.n_parameters/1e6,
                    "trainable_params": sum(p.numel() for p in trainable_params),
                },
                "training": vars(args),
                "lora_config": lora_config,
                "dataset_info": {
                    "name": args.dataset,
                    "size": len(dataset),
                    "vocab_size": tokenizer.vocab_size
                }
            },
            name=f"corrected-instruction-{model.n_parameters/1e6:.0f}M",
            tags=["instruction-tuning", "lora", "text-diffusion", "corrected"],
            notes="Corrected instruction finetuning without special token issues",
            save_code=True,
            mode="online"
        )
        print("✅ Wandb initialized successfully!")
    except Exception as e:
        print(f"⚠️ Wandb initialization failed: {e}")
        wandb.init(mode="disabled")
    
    # Callbacks
    callbacks = [
        PlottingData(LOG_FREQUENCIES["plot_frequency"], model),
        SchedulerUpdater(LOG_FREQUENCIES["scheduler_update_frequency"], model),
        WriteText(LOG_FREQUENCIES["text_generation_frequency"], model, OUTPUT_DIR),
        WandbLogger(LOG_FREQUENCIES["wandb_log_frequency"])
    ]
    
    # Wandb logger
    run_name = f"corrected-instruction-{model.n_parameters/1e6:.0f}M"
    wandb_logger = WandBLogger(project="text-diffusion-instruction-corrected", name=run_name, log_artifacts=False)
    
    # Mixed precision
    bf16_supported = torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False
    precision = 'amp_bf16' if bf16_supported else 'amp_fp16'
    print(f"Using mixed precision: {precision}")
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Trainer
    trainer = composer.Trainer(
        model=model,
        train_dataloader=train_loader,
        eval_dataloader=None,
        max_duration=f'{n_iters}ba',
        device='gpu',
        callbacks=callbacks,
        precision=precision,
        optimizers=optimizer,
        loggers=[wandb_logger],
        run_name=run_name,
        schedulers=lr_scheduler,
        step_schedulers_every_batch=True,
        save_folder=OUTPUT_DIR,
        save_filename=f"corrected_lora_{'{batch:06d}'}ba_instruction_{model.n_parameters/1e6:.0f}M.pt",
        save_latest_filename="latest_corrected",
        save_overwrite=True,
        save_num_checkpoints_to_keep=3,
        save_interval='2000ba',
        save_weights_only=True,
        algorithms=[FindUnused(), GradientClipping(clipping_type='norm', clipping_threshold=1.0)],
        device_train_microbatch_size=8
    )
    
    print(f"\n🚀 Starting corrected instruction finetuning")
    print(f"Dataset: {args.dataset} ({len(dataset)} examples)")
    print(f"Vocabulary: {tokenizer.vocab_size} tokens (standard BERT)")
    print(f"Epochs: {EPOCHS}")
    print(f"Total iterations: {n_iters:,}")
    print(f"Warmup iterations: {warmup_iters:,}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Batch size: {BATCH_SIZE}")
    print("=" * 60)
    
    trainer.fit()
    
    # Save final LoRA weights
    final_path = os.path.join(OUTPUT_DIR, f"final_corrected_lora_instruction_{model.n_parameters/1e6:.0f}M.pt")
    torch.save({
        'state': {'model': model.state_dict()},
        'lora_config': lora_config,
        'training_config': {
            'checkpoint_path': CHECKPOINT_PATH,
            'batch_size': BATCH_SIZE,
            'epochs': EPOCHS,
            'output_dir': OUTPUT_DIR,
            'gpu': args.gpu,
            'dataset': args.dataset,
            'learning_rate': args.learning_rate,
            'lora_rank': args.lora_rank,
            'lora_alpha': args.lora_alpha,
            'weight_decay': args.weight_decay
        },
        'model_config': {
            'embed_dim': embed_dim,
            'hidden_dim': hidden_dim,
            'qkv_dim': qkv_dim,
            'num_heads': num_heads,
            'cond_dim': cond_dim,
            'n_blocks': n_blocks
        }
    }, final_path)
    
    wandb.finish()
    print("\n" + "=" * 60)
    print("✅ Corrected instruction finetuning completed!")
    print(f"📁 Final checkpoint: {final_path}")
    print("🎯 Ready for inference!")
    print("=" * 60)


if __name__ == "__main__":
    main()