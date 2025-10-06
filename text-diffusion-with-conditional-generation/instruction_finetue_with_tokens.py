#!/usr/bin/env python3
"""
Enhanced Instruction Finetuning script for Text Diffusion model using LoRA.
Includes special tokens, improved data formatting, and optimized training.
"""

import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LinearLR, SequentialLR, CosineAnnealingLR

from continous_diffusion.diffusion import DiffusionModel
from continous_diffusion.lora import (
    apply_lora_to_model, 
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


# Enhanced LoRA configuration with exact target modules
ENHANCED_LORA_CONFIG = {
    "attention": {
        "target_modules": ["W_qkv", "W_out"],  # SelfAttention projections
        "rank": 16,
        "alpha": 16.0,
        "dropout": 0.1
    },
    "feedforward": {
        "target_modules": ["feedforward.0", "feedforward.2"],  # MLP layers in DiTBlock
        "rank": 8,    # Lower rank for MLP
        "alpha": 8.0,
        "dropout": 0.1
    },
    "embedding": {
        "target_modules": ["embedding_to_hidden", "hidden_to_logits"],  # I/O projections
        "rank": 12,   # Medium rank for embeddings
        "alpha": 12.0,
        "dropout": 0.05
    }
}


def setup_enhanced_tokenizer():
    """
    Setup tokenizer with instruction-specific special tokens for dialog-summary style training.
    Similar to the preprocessing shown in the image for question-answer separation.
    """
    tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    
    # Add instruction-specific special tokens for clear Q&A separation
    special_tokens = {
        'pad_token': '[PAD]',
        'additional_special_tokens': [
            '[INST]',      # Instruction start (like "Summarize the following conversation")
            '[/INST]',     # Instruction end  
            '[INPUT]',     # Input context start (like dialogue content)
            '[/INPUT]',    # Input context end
            '[RESP]',      # Response start (like "Summary:")
            '[/RESP]',     # Response end
            '[SEP]',       # Separator token for different parts
            '[START]',     # Start of sequence
            '[END]'        # End of sequence
        ]
    }
    
    num_added = tokenizer.add_special_tokens(special_tokens)
    print(f"✅ Added {num_added} special tokens for instruction-response separation")
    print(f"Updated vocab size: {tokenizer.vocab_size}")
    print(f"Special tokens: {list(tokenizer.get_added_vocab().keys())}")
    
    return tokenizer


def load_instruction_dataset(dataset_name: str = "tatsu-lab/alpaca", max_samples: int = None):
    """
    Load and prepare instruction-following dataset with enhanced formatting.
    Uses dialog-summary style preprocessing with clear instruction/response separation.
    """
    print(f"Loading instruction dataset: {dataset_name}")
    
    if dataset_name == "tatsu-lab/alpaca":
        dataset = load_dataset("tatsu-lab/alpaca")['train']
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))
            
        def format_alpaca_enhanced(example):
            """
            Format with special tokens for better instruction following.
            Similar to dialog-summary preprocessing: clear instruction + input + response structure.
            """
            instruction = example['instruction'].strip()
            inp = example.get('input', '').strip()
            output = example['output'].strip()
            
            # Create structured format similar to "Summarize the following conversation" approach
            if inp:
                # Format: [START][INST]instruction[/INST][INPUT]input_content[/INPUT][SEP][RESP]response[/RESP][END]
                text = f"[START][INST]{instruction}[/INST][INPUT]{inp}[/INPUT][SEP][RESP]{output}[/RESP][END]"
            else:
                # Format: [START][INST]instruction[/INST][SEP][RESP]response[/RESP][END]
                text = f"[START][INST]{instruction}[/INST][SEP][RESP]{output}[/RESP][END]"
            
            return {"text": text}
            
        dataset = dataset.map(format_alpaca_enhanced)
        
    elif dataset_name == "databricks/databricks-dolly-15k":
        # Commercial-friendly alternative with enhanced formatting
        dataset = load_dataset("databricks/databricks-dolly-15k")['train']
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))
            
        def format_dolly_enhanced(example):
            """
            Format Dolly dataset with dialog-summary style token structure.
            """
            instruction = example['instruction'].strip()
            context = example.get('context', '').strip()
            response = example['response'].strip()
            
            if context:
                # Include context as input similar to dialogue in dialog-summary task
                text = f"[START][INST]{instruction}[/INST][INPUT]{context}[/INPUT][SEP][RESP]{response}[/RESP][END]"
            else:
                text = f"[START][INST]{instruction}[/INST][SEP][RESP]{response}[/RESP][END]"
            
            return {"text": text}
            
        dataset = dataset.map(format_dolly_enhanced)
        
    elif dataset_name == "dialog-summary-custom":
        # Custom dialog-summary style dataset (example implementation)
        # This would be similar to the preprocessing shown in your image
        print("Loading dialog-summary style dataset...")
        
        def format_dialog_summary(example):
            """
            Format dialog-summary pairs exactly like shown in the image.
            """
            dialogue = example.get('dialogue', '').strip()
            summary = example.get('summary', '').strip()
            
            # Replicate the exact format from the image
            instruction = "Summarize the following conversation"
            text = f"[START][INST]{instruction}[/INST][INPUT]{dialogue}[/INPUT][SEP][RESP]{summary}[/RESP][END]"
            
            return {"text": text}
        
        # Example placeholder - replace with your actual dialog-summary dataset
        try:
            dataset = load_dataset("knkarthick/dialogsum")['train']  # Example dataset
            dataset = dataset.map(format_dialog_summary)
        except Exception as e:
            print(f"⚠️ Error loading dialog-summary dataset: {e}")
            print("Using Alpaca dataset as fallback...")
            dataset = load_dataset("tatsu-lab/alpaca")['train']
            dataset = dataset.map(format_alpaca_enhanced)
        
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    
    print(f"✅ Loaded {len(dataset)} instruction examples with enhanced token formatting")
    
    # Print sample for verification
    print("\nSample formatted example with special tokens:")
    sample_text = dataset[0]['text']
    print(f"Length: {len(sample_text)} characters")
    print("-" * 50)
    print(sample_text[:300] + "..." if len(sample_text) > 300 else sample_text)
    print("-" * 50)
    
    return dataset


def setup_lora_model(model, lora_config: Dict[str, Dict[str, Any]]):
    """
    Apply LoRA to the model based on enhanced configuration.
    """
    print("Applying enhanced LoRA adaptation...")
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
    parser = argparse.ArgumentParser(description="Enhanced instruction finetune text diffusion model with LoRA")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to pretrained checkpoint")
    parser.add_argument("--dataset", type=str, default="tatsu-lab/alpaca", help="Instruction dataset to use")
    parser.add_argument("--max_samples", type=int, default=None, help="Maximum number of samples to use")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay for regularization")
    parser.add_argument("--output_dir", type=str, default="./checkpoints_instruction_enhanced/", help="Output directory")
    parser.add_argument("--gpu", type=str, default="0", help="GPU to use")
    parser.add_argument("--resume", type=str, default=None, help="Resume from LoRA checkpoint")
    
    args = parser.parse_args()
    
    # Set CUDA device
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"🚀 Starting enhanced instruction finetuning")
    print(f"Using device: {device}")
    print(f"Loading checkpoint: {args.checkpoint}")
    
    # Validate checkpoint exists
    if not os.path.exists(args.checkpoint):
        print(f"❌ Checkpoint file not found: {args.checkpoint}")
        print("Available checkpoint files:")
        checkpoint_dir = os.path.dirname(args.checkpoint)
        if os.path.exists(checkpoint_dir):
            for f in os.listdir(checkpoint_dir):
                if f.endswith('.pt'):
                    print(f"  - {os.path.join(checkpoint_dir, f)}")
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    
    # Setup enhanced tokenizer
    tokenizer = setup_enhanced_tokenizer()
    
    # Load instruction dataset
    dataset = load_instruction_dataset(args.dataset, args.max_samples)
    
    def tokenize_function(examples):
        """
        Enhanced tokenization function that properly handles special tokens.
        Includes attention mask setup for instruction-response separation.
        """
        # Tokenize with special tokens preserved
        tokenized = tokenizer(
            examples["text"], 
            padding="max_length", 
            truncation=True, 
            max_length=512,
            return_tensors=None,  # Don't return tensors yet for batched mapping
            add_special_tokens=False  # We handle special tokens manually
        )
        
        # Create labels for training (copy of input_ids for causal LM)
        tokenized['labels'] = tokenized['input_ids'].copy()
        
        return tokenized
    
    print("Tokenizing dataset...")
    tokenized_datasets = dataset.map(tokenize_function, batched=True, remove_columns=dataset.column_names)
    tokenized_datasets.set_format("torch")
    
    # Create model with same architecture as training
    embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks = 512, 2048, 512, 8, 128, 10
    model = DiffusionModel(embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks, tokenizer, p_self_cond=0.5)
    
    print(f"Model parameters: {model.n_parameters/1e6:.2f}M")
    
    # Resize embeddings for new special tokens (critical step!)
    original_vocab_size = len(tokenizer) - len(tokenizer.get_added_vocab())
    new_vocab_size = len(tokenizer)
    
    print(f"Resizing model embeddings from {original_vocab_size} to {new_vocab_size}")
    
    # Resize embedding layers to accommodate new tokens
    if hasattr(model, 'embedding'):
        # If your model has direct embedding layers
        old_embeddings = model.embedding
        new_embeddings = torch.nn.Embedding(new_vocab_size, old_embeddings.embedding_dim)
        new_embeddings.weight.data[:original_vocab_size] = old_embeddings.weight.data
        # Initialize new token embeddings with small random values
        torch.nn.init.normal_(new_embeddings.weight.data[original_vocab_size:], std=0.02)
        model.embedding = new_embeddings
    
    # Update transformer input/output projections
    model.transformer.embedding_to_hidden = torch.nn.Linear(4*embed_dim, hidden_dim)
    model.transformer.hidden_to_logits = torch.nn.Linear(hidden_dim, new_vocab_size)  # Use new vocab size
    
    # Load pretrained weights with proper error handling
    print("🔄 Loading pretrained checkpoint...")
    try:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if 'state' in checkpoint:
            missing_keys, unexpected_keys = model.load_state_dict(checkpoint['state']['model'], strict=False)
        else:
            missing_keys, unexpected_keys = model.load_state_dict(checkpoint, strict=False)
        
        if missing_keys:
            print(f"⚠️ Missing keys (expected due to embedding resize): {missing_keys[:5]}...")
        if unexpected_keys:
            print(f"⚠️ Unexpected keys: {unexpected_keys[:5]}...")
            
        print("✅ Loaded pretrained checkpoint successfully")
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        raise e
    
    # Apply enhanced LoRA configuration
    model = setup_lora_model(model, ENHANCED_LORA_CONFIG)
    
    # Setup training
    sampler = composer.utils.dist.get_sampler(tokenized_datasets)
    train_loader = DataLoader(tokenized_datasets, batch_size=args.batch_size, sampler=sampler)
    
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
    
    # Learning rate scheduler with longer warmup for instruction tuning
    iters_per_epoch = len(train_loader)
    n_iters = iters_per_epoch * args.epochs
    warmup_iters = int(n_iters * 0.15)  # 15% warmup for better stability
    
    warmup_scheduler = LinearLR(optimizer, start_factor=0.05, end_factor=1.0, total_iters=warmup_iters)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=n_iters - warmup_iters, eta_min=args.learning_rate * 0.05)
    lr_scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_iters])
    
    # Initialize Wandb with enhanced config
    try:
        wandb.init(
            project="text-diffusion-instruction-enhanced",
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
                "lora_config": ENHANCED_LORA_CONFIG,
                "dataset_info": {
                    "name": args.dataset,
                    "size": len(dataset),
                    "vocab_size": tokenizer.vocab_size
                }
            },
            name=f"enhanced-instruction-{model.n_parameters/1e6:.0f}M",
            tags=["instruction-tuning", "lora", "text-diffusion", "enhanced", "special-tokens"],
            notes="Enhanced instruction finetuning with special tokens and optimized LoRA",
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
        WriteText(LOG_FREQUENCIES["text_generation_frequency"], model),
        WandbLogger(LOG_FREQUENCIES["wandb_log_frequency"])
    ]
    
    # Wandb logger
    run_name = f"enhanced-instruction-{model.n_parameters/1e6:.0f}M"
    wandb_logger = WandBLogger(project="text-diffusion-instruction-enhanced", name=run_name, log_artifacts=False)
    
    # Mixed precision
    bf16_supported = torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False
    precision = 'amp_bf16' if bf16_supported else 'amp_fp16'
    print(f"Using mixed precision: {precision}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save configuration with enhanced token info
    config_path = os.path.join(args.output_dir, "training_config.json")
    with open(config_path, 'w') as f:
        json.dump({
            "args": vars(args),
            "lora_config": ENHANCED_LORA_CONFIG,
            "model_config": {
                "embed_dim": embed_dim,
                "hidden_dim": hidden_dim,
                "qkv_dim": qkv_dim,
                "num_heads": num_heads,
                "cond_dim": cond_dim,
                "n_blocks": n_blocks
            },
            "tokenizer_config": {
                "original_vocab_size": 30522,  # BERT base vocab
                "new_vocab_size": tokenizer.vocab_size,
                "added_tokens": list(tokenizer.get_added_vocab().keys()),
                "special_tokens_map": {
                    "start_token": "[START]",
                    "end_token": "[END]",
                    "inst_start": "[INST]",
                    "inst_end": "[/INST]",
                    "input_start": "[INPUT]",
                    "input_end": "[/INPUT]",
                    "resp_start": "[RESP]",
                    "resp_end": "[/RESP]",
                    "separator": "[SEP]"
                }
            }
        }, f, indent=2)
    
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
        save_folder=args.output_dir,
        save_filename=f"enhanced_lora_{'{batch:06d}'}ba_instruction_{model.n_parameters/1e6:.0f}M.pt",
        save_latest_filename="latest_enhanced",
        save_overwrite=True,
        save_num_checkpoints_to_keep=5,
        save_interval='1000ba',  # More frequent saves for instruction tuning
        save_weights_only=True,
        algorithms=[FindUnused(), GradientClipping(clipping_type='norm', clipping_threshold=0.5)],
        device_train_microbatch_size=8  # Smaller microbatch for stability
    )
    
    print(f"\n🚀 Starting enhanced instruction finetuning with special tokens")
    print(f"Dataset: {args.dataset} ({len(dataset)} examples)")
    print(f"Vocabulary: {tokenizer.vocab_size} tokens (added {len(tokenizer.get_added_vocab())} special tokens)")
    print(f"Special tokens: {list(tokenizer.get_added_vocab().keys())}")
    print(f"Epochs: {args.epochs}")
    print(f"Total iterations: {n_iters:,}")
    print(f"Warmup iterations: {warmup_iters:,}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Batch size: {args.batch_size}")
    print("=" * 60)
    print("📝 Sample training format:")
    print(f"[START][INST]instruction[/INST][INPUT]input[/INPUT][SEP][RESP]response[/RESP][END]")
    print("=" * 60)
    
    trainer.fit()
    
    # Save final enhanced LoRA weights with complete token configuration
    final_path = os.path.join(args.output_dir, f"final_enhanced_lora_instruction_{model.n_parameters/1e6:.0f}M.pt")
    torch.save({
        'state': {'model': model.state_dict()},
        'lora_config': ENHANCED_LORA_CONFIG,
        'tokenizer_config': {
            'vocab_size': tokenizer.vocab_size,
            'added_vocab': tokenizer.get_added_vocab(),
            'special_tokens_map': {
                "start_token": "[START]",
                "end_token": "[END]", 
                "inst_start": "[INST]",
                "inst_end": "[/INST]",
                "input_start": "[INPUT]",
                "input_end": "[/INPUT]",
                "resp_start": "[RESP]",
                "resp_end": "[/RESP]",
                "separator": "[SEP]"
            }
        },
        'args': vars(args),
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
    print("✅ Enhanced instruction finetuning completed!")
    print(f"📁 Final checkpoint: {final_path}")
    print(f"📁 Config saved: {config_path}")
    print("🎯 Ready for inference with enhanced instruction following!")
    print("=" * 60)


if __name__ == "__main__":
    main()