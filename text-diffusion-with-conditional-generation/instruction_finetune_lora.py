#!/usr/bin/env python3
"""
Instruction Finetuning script for Text Diffusion model using LoRA.
Loads a pretrained checkpoint and finetunes it on instruction-following data.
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


def setup_enhanced_tokenizer():
    """
    Setup tokenizer using existing BERT tokens to avoid embedding resizing issues.
    Uses standard BERT special tokens for instruction-response separation.
    """
    tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    
    # Set pad token if not already set
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    
    print(f"✅ Using standard BERT tokenizer")
    print(f"Vocab size: {tokenizer.vocab_size}")
    print(f"Special tokens: [CLS], [SEP], [MASK], [PAD], [UNK]")
    
    return tokenizer


def load_instruction_dataset(dataset_name: str = "tatsu-lab/alpaca", max_samples: int = 50000):
    """
    Load and prepare instruction-following dataset.
    """
    print(f"Loading instruction dataset: {dataset_name}")
    
    if dataset_name == "tatsu-lab/alpaca":
        dataset = load_dataset("tatsu-lab/alpaca")['train']
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))
            
        def format_alpaca(example):
            instruction = example['instruction'].strip()
            inp = example.get('input', '').strip()
            output = example['output'].strip()

            # Use standard format with [CLS], [SEP] tokens that exist in BERT vocab
            if example['input']:
                text = f"[CLS] Instruction: {instruction} [SEP] Input: {inp} [SEP] Response: {output}"
            else:
                text = f"[CLS] Instruction: {instruction} [SEP] Response: {output}"
            return {"text": text}
            
        dataset = dataset.map(format_alpaca)
        
    elif dataset_name == "databricks/databricks-dolly-15k":
        # Commercial-friendly alternative with enhanced formatting
        dataset = load_dataset("databricks/databricks-dolly-15k")['train']
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))
            
        def format_dolly(example):
            """
            Format Dolly dataset using standard BERT tokens.
            """
            instruction = example['instruction'].strip()
            context = example.get('context', '').strip()
            response = example['response'].strip()
            
            if context:
                text = f"[CLS] Instruction: {instruction} [SEP] Context: {context} [SEP] Response: {response}"
            else:
                text = f"[CLS] Instruction: {instruction} [SEP] Response: {response}"
            
            return {"text": text}
            
        dataset = dataset.map(format_dolly)
        
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    
    print(f"Loaded {len(dataset)} instruction examples")
    return dataset


def setup_lora_model(model, lora_config: Dict[str, Dict[str, Any]]):
    """
    Apply LoRA to the model based on configuration.
    """
    print("Applying LoRA adaptation...")
    original_params = count_trainable_params(model)
    
    # Apply LoRA to different components
    for component_name, config in lora_config.items():
        print(f"Applying LoRA to {component_name} layers...")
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
    parser = argparse.ArgumentParser(description="Instruction finetune text diffusion model with LoRA")
    parser.add_argument("--dataset", type=str, default="tatsu-lab/alpaca", help="Instruction dataset to use")
    parser.add_argument("--max_samples", type=int, default=50000, help="Maximum number of samples to use")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--lora_rank", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=float, default=16.0, help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout rate")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay for regularization")
    parser.add_argument("--gpu", type=str, default="0", help="GPU to use")
    
    CHECKPOINT_PATH = "./checkpoints_lr1e-4_fineweb/it010000_0f_1epoch460.19M.pt"
    BATCH_SIZE = 32
    EPOCHS = 3
    OUTPUT_DIR = "./finetune_LORA_checkpoint/"

    args = parser.parse_args()
    
    # Set CUDA device
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Using device: {device}")
    print(f"Loading checkpoint: {CHECKPOINT_PATH}")
    
    # Load tokenizer (same as training)
    tokenizer = setup_enhanced_tokenizer()
    
    # Load instruction dataset
    dataset = load_instruction_dataset(args.dataset, args.max_samples)
    
    def tokenize_function(examples):
        """
        Enhanced tokenization function with instruction/input masking.
        Only the response part will contribute to the loss during training.
        """
        batch_input_ids = []
        batch_labels = []
        batch_attention_mask = []
        
        for text in examples["text"]:
            # Tokenize the full text
            encoded = tokenizer(
                text,
                padding=False,
                truncation=True,
                max_length=256,
                return_tensors=None,
                add_special_tokens=False
            )
            
            input_ids = encoded['input_ids']
            attention_mask = encoded['attention_mask']
            
            # Create labels with masking for instruction/input parts
            labels = input_ids.copy()
            
            # Find "Response:" in the tokenized text to start training from there
            sep_token_id = tokenizer.convert_tokens_to_ids('[SEP]')
            
            # Find all [SEP] token positions
            sep_positions = [i for i, token_id in enumerate(input_ids) if token_id == sep_token_id]
            
            # Look for "Response:" text after the last [SEP]
            response_start_idx = None
            response_tokens = tokenizer.encode("Response:", add_special_tokens=False)
            
            if sep_positions:
                # Start searching after the last [SEP] token
                search_start = sep_positions[-1] + 1
                
                # Find "Response:" tokens
                for i in range(search_start, len(input_ids) - len(response_tokens) + 1):
                    if input_ids[i:i+len(response_tokens)] == response_tokens:
                        response_start_idx = i + len(response_tokens)
                        break
            
            if response_start_idx is not None:
                # Mask everything before the response content
                for i in range(response_start_idx):
                    labels[i] = -100
                    
                # Skip whitespace tokens at the start of response
                while (response_start_idx < len(labels) and 
                       tokenizer.decode([input_ids[response_start_idx]]).strip() == ""):
                    labels[response_start_idx] = -100
                    response_start_idx += 1
                        
            else:
                # Fallback: if "Response:" not found, mask first 60% (conservative estimate)
                mask_until = int(len(labels) * 0.6)
                for i in range(mask_until):
                    labels[i] = -100
            
            batch_input_ids.append(input_ids)
            batch_labels.append(labels)
            batch_attention_mask.append(attention_mask)
        
        # Pad sequences to max_length
        max_len = 256
        
        padded_input_ids = []
        padded_labels = []
        padded_attention_mask = []
        
        for input_ids, labels, attention_mask in zip(batch_input_ids, batch_labels, batch_attention_mask):
            # Pad or truncate to max_length
            if len(input_ids) < max_len:
                # Pad with pad_token_id
                pad_length = max_len - len(input_ids)
                input_ids.extend([tokenizer.pad_token_id] * pad_length)
                labels.extend([-100] * pad_length)  # Mask padding tokens
                attention_mask.extend([0] * pad_length)
            else:
                # Truncate
                input_ids = input_ids[:max_len]
                labels = labels[:max_len]
                attention_mask = attention_mask[:max_len]
                
            padded_input_ids.append(input_ids)
            padded_labels.append(labels)
            padded_attention_mask.append(attention_mask)
        
        return {
            'input_ids': padded_input_ids,
            'labels': padded_labels,
            'attention_mask': padded_attention_mask
        }
    
    print("Tokenizing dataset with instruction/input masking...")
    tokenized_datasets = dataset.map(tokenize_function, batched=True, remove_columns=dataset.column_names)
    tokenized_datasets.set_format("torch")
    
    # Debug: Show example of masking
    print("\nMasking Debug Example:")
    sample_idx = 0
    sample_text = dataset[sample_idx]['text']
    sample_tokens = tokenized_datasets[sample_idx]
    
    print(f"Original text: {sample_text[:200]}...")
    print(f"Input IDs length: {len(sample_tokens['input_ids'])}")
    print(f"Labels with -100 (masked): {sum(1 for x in sample_tokens['labels'] if x == -100)}")
    print(f"Labels for training: {sum(1 for x in sample_tokens['labels'] if x != -100)}")
    
    # Show which tokens are masked vs unmasked
    input_ids = sample_tokens['input_ids'][:50]  # First 50 tokens
    labels = sample_tokens['labels'][:50]
    print("\nFirst 50 tokens (M=masked, T=trainable):")
    for i, (token_id, label) in enumerate(zip(input_ids, labels)):
        token = tokenizer.decode([token_id])
        mask_status = "M" if label == -100 else "T"
        print(f"{i:2d}: {token:10s} [{mask_status}]")
    print("-" * 50)
    
    # Create model with same architecture as training
    embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks = 512, 2048, 512, 8, 128, 10
    model = DiffusionModel(embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks, tokenizer, p_self_cond=0.5)
    
    print(f"Model parameters: {model.n_parameters/1e6:.2f}M")
    
    # Load pretrained weights
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint['state']['model'])
    print("✅ Loaded pretrained checkpoint")
    
    # Verify tokenizer and model vocab sizes match
    model_vocab_size = model.embedder.num_embeddings
    tokenizer_vocab_size = tokenizer.vocab_size
    
    if tokenizer_vocab_size != model_vocab_size:
        print(f"⚠️ Warning: Tokenizer vocab size ({tokenizer_vocab_size}) != Model vocab size ({model_vocab_size})")
    else:
        print(f"✅ Tokenizer and model vocab sizes match: {tokenizer_vocab_size}")
    
    # Apply LoRA with simple config for instruction finetuning
    lora_config = INSTRUCTION_LORA_CONFIG.copy()
    for component in lora_config:
        lora_config[component]["rank"] = args.lora_rank
        lora_config[component]["alpha"] = args.lora_alpha
        lora_config[component]["dropout"] = args.lora_dropout
    
    model = setup_lora_model(model, lora_config)
    
    # Double-check that only LoRA parameters are trainable
    trainable_params = []
    frozen_params = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable_params.append((name, param.numel()))
        else:
            frozen_params.append((name, param.numel()))
    
    print(f"\nTrainable parameters ({len(trainable_params)}):")
    for name, count in trainable_params[:10]:  # Show first 10
        print(f"  {name}: {count:,}")
    if len(trainable_params) > 10:
        print(f"  ... and {len(trainable_params) - 10} more")
    
    print(f"Total trainable: {sum(count for _, count in trainable_params):,}")
    print(f"Total frozen: {sum(count for _, count in frozen_params):,}")
    
    # Setup training
    sampler = composer.utils.dist.get_sampler(tokenized_datasets)
    train_loader = DataLoader(tokenized_datasets, batch_size=BATCH_SIZE, sampler=sampler)
    
    # Optimizer - only for LoRA parameters
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=args.weight_decay  # Configurable weight decay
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
            project=f"text-diffusion-instruction-lora",
            entity=WANDB_CONFIG["entity"],
            config={
                **{
                    "embed_dim": embed_dim,
                    "hidden_dim": hidden_dim,
                    "qkv_dim": qkv_dim,
                    "num_heads": num_heads,
                    "cond_dim": cond_dim,
                    "n_blocks": n_blocks,
                    "n_parameters_millions": model.n_parameters/1e6,
                    "trainable_params": count_trainable_params(model),
                },
                **vars(args)
            },
            name=f"instruction-lora-{model.n_parameters/1e6:.0f}M-r{args.lora_rank}",
            tags=["instruction-tuning", "lora", "text-diffusion"],
            notes="Instruction finetuning with LoRA adaptation",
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
    run_name = f"instruction-lora-{model.n_parameters/1e6:.0f}M-r{args.lora_rank}"
    wandb_logger = WandBLogger(project="text-diffusion-instruction-lora", name=run_name, log_artifacts=False)
    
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
        save_filename=f"lora_r{args.lora_rank}_{'{batch:06d}'}ba_instruction_{model.n_parameters/1e6:.0f}M.pt",
        save_latest_filename="latest_lora",
        save_overwrite=True,
        save_num_checkpoints_to_keep=3,
        save_interval='2000ba',
        save_weights_only=True,
        algorithms=[FindUnused(), GradientClipping(clipping_type='norm', clipping_threshold=1.0)],
        device_train_microbatch_size=8  # Smaller microbatch for finetuning
    )

    print(f"Starting instruction finetuning for {EPOCHS} epochs...")
    print(f"Total iterations: {n_iters}")
    print(f"Warmup iterations: {warmup_iters}")
    
    trainer.fit()
    
    # Save final LoRA weights
    final_path = os.path.join(OUTPUT_DIR, f"final_lora_r{args.lora_rank}_instruction_{model.n_parameters/1e6:.0f}M.pt")
    torch.save({
        'state': {'model': model.state_dict()},
        'lora_config': lora_config,
        'args': vars(args)
    }, final_path)
    
    wandb.finish()
    print("✅ Instruction finetuning completed!")
    print(f"Final checkpoint saved to: {final_path}")


if __name__ == "__main__":
    main()