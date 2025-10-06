#!/usr/bin/env python3
"""
Instruction Finetuning script for Text Diffusion model using LoRA with Semantic Tokens.
Uses custom semantic tokens like [Instruction], [Input], [Output] for better structure identification.
"""

import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LinearLR, SequentialLR, CosineAnnealingLR
from torch import nn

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


def setup_semantic_tokenizer():
    """
    Setup tokenizer with semantic special tokens for instruction identification.
    Adds [Instruction], [Input], [Output] tokens for clear semantic separation.
    """
    tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    
    # Add semantic special tokens for instruction structure with closing tags
    semantic_tokens = {
        'pad_token': '[PAD]',
        'additional_special_tokens': [
            '[Instruction]',   # Marks instruction content start
            '[/instruction]',  # Marks instruction content end
            '[Input]',         # Marks input/context content start
            '[/input]',        # Marks input/context content end
            '[Output]',        # Marks expected output/response start
            '[/output]',       # Marks expected output/response end
        ]
    }
    
    num_added = tokenizer.add_special_tokens(semantic_tokens)

    print(f"✅ Added {num_added} semantic special tokens")
    print(f"Updated vocab size: {len(tokenizer)}")  # Use len(tokenizer) for actual size
    print(f"Semantic tokens: {list(tokenizer.get_added_vocab().keys())}")
    
    # Verify semantic token IDs
    for token in ['[Instruction]', '[/instruction]', '[Input]', '[/input]', '[Output]', '[/output]']:
        token_id = tokenizer.convert_tokens_to_ids(token)
        print(f"   {token} → ID: {token_id}")
    
    return tokenizer


def load_instruction_dataset(dataset_name: str = "tatsu-lab/alpaca", max_samples: int = 50000):
    """
    Load and prepare instruction-following dataset with semantic token formatting.
    """
    print(f"Loading instruction dataset: {dataset_name}")
    
    if dataset_name == "tatsu-lab/alpaca":
        dataset = load_dataset("tatsu-lab/alpaca")['train']
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))
            
        def format_alpaca_semantic(example):
            instruction = example['instruction'].strip()
            inp = example.get('input', '').strip()
            output = example['output'].strip()

            # New semantic token structure with closing tags
            if example['input']:
                text = f"[CLS] [Instruction] {instruction} [/instruction] [Input] {inp} [/input] [Output] {output}[/output][SEP]"
            else:
                text = f"[CLS] [Instruction] {instruction} [/instruction] [Output] {output}[/output][SEP]"
            return {"text": text}
            
        dataset = dataset.map(format_alpaca_semantic)
        
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    
    print(f"Loaded {len(dataset)} instruction examples")
    
    # Print sample for verification
    print("\nSample formatted example:")
    sample_text = dataset[0]['text']
    print("-" * 50)
    print(sample_text[:300] + "..." if len(sample_text) > 300 else sample_text)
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
    parser = argparse.ArgumentParser(description="Instruction finetune text diffusion model with LoRA and semantic tokens")
    parser.add_argument("--dataset", type=str, default="tatsu-lab/alpaca", help="Instruction dataset to use")
    parser.add_argument("--max_samples", type=int, default=50000, help="Maximum number of samples to use")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--lora_rank", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=float, default=16.0, help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout rate")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay for regularization")
    parser.add_argument("--gpu", type=str, default="0", help="GPU to use")
    
    # Hardcoded configuration
    CHECKPOINT_PATH = "./checkpoints_lr1e-4_fineweb/it010000_0f_1epoch460.19M.pt"
    BATCH_SIZE = 32
    EPOCHS = 3
    OUTPUT_DIR = "./finetune_LORA_semantic_checkpoint/"

    args = parser.parse_args()
    
    # Set CUDA device
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"🚀 Starting semantic token instruction finetuning")
    print(f"Using device: {device}")
    print(f"Loading checkpoint: {CHECKPOINT_PATH}")
    print(f"Output directory: {OUTPUT_DIR}")
    
    # Load tokenizer with semantic tokens
    tokenizer = setup_semantic_tokenizer()
    
    # Load instruction dataset
    dataset = load_instruction_dataset(args.dataset, args.max_samples)
    
    def tokenize_function(examples):
        """
        Enhanced tokenization function with semantic token-based masking.
        Only the output part (after [Output] token) will contribute to the loss.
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
            
            # Find semantic token positions for precise masking
            output_token_id = tokenizer.convert_tokens_to_ids('[Output]')
            output_end_token_id = tokenizer.convert_tokens_to_ids('[/output]')
            sep_token_id = tokenizer.convert_tokens_to_ids('[SEP]')
            
            # Find [Output] and [/output] token positions
            output_positions = [i for i, token_id in enumerate(input_ids) if token_id == output_token_id]
            output_end_positions = [i for i, token_id in enumerate(input_ids) if token_id == output_end_token_id]
            sep_positions = [i for i, token_id in enumerate(input_ids) if token_id == sep_token_id]
            
            if output_positions and output_end_positions:
                # Get the positions
                output_start_pos = output_positions[0]
                output_end_pos = output_end_positions[0]
                
                # Training should start after [Output] token and end before [/output] token
                response_start_idx = output_start_pos + 1  # Start after [Output]
                response_end_idx = output_end_pos  # End before [/output]
                
                # Mask everything before the response content
                for i in range(response_start_idx):
                    labels[i] = -100
                
                # Mask everything after the response content (including [/output] and [SEP])
                for i in range(response_end_idx, len(labels)):
                    labels[i] = -100
                    
                # Skip whitespace tokens at start of response
                while (response_start_idx < response_end_idx and 
                       tokenizer.decode([input_ids[response_start_idx]]).strip() == ""):
                    labels[response_start_idx] = -100
                    response_start_idx += 1
                    
            elif output_positions:
                # Fallback: if [/output] not found, mask up to [Output] token + some buffer
                output_pos = output_positions[0]
                mask_until = output_pos + 1
                for i in range(mask_until):
                    labels[i] = -100
                    
            else:
                # Fallback: if [Output] token not found, mask first 60%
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
    
    print("Tokenizing dataset with semantic token masking...")
    tokenized_datasets = dataset.map(tokenize_function, batched=True, remove_columns=dataset.column_names)
    tokenized_datasets.set_format("torch")
    
    # Debug: Show example of semantic token masking
    print("\nSemantic Token Masking Debug Example:")
    sample_idx = 0
    sample_text = dataset[sample_idx]['text']
    sample_tokens = tokenized_datasets[sample_idx]
    
    print(f"Original text: {sample_text[:200]}...")
    print(f"Input IDs length: {len(sample_tokens['input_ids'])}")
    print(f"Labels with -100 (masked): {sum(1 for x in sample_tokens['labels'] if x == -100)}")
    print(f"Labels for training: {sum(1 for x in sample_tokens['labels'] if x != -100)}")
    
    # Show which tokens are masked vs unmasked with semantic context
    input_ids = sample_tokens['input_ids'][:60]  # First 60 tokens
    labels = sample_tokens['labels'][:60]
    print("\nFirst 60 tokens with semantic structure (M=masked, T=trainable):")
    for i, (token_id, label) in enumerate(zip(input_ids, labels)):
        token = tokenizer.decode([token_id])
        mask_status = "M" if label == -100 else "T"
        
        # Highlight semantic tokens including closing tags
        if token in ['[CLS]', '[Instruction]', '[/instruction]', '[Input]', '[/input]', '[Output]', '[/output]', '[SEP]']:
            print(f"{i:2d}: {token:15s} [{mask_status}] ← SEMANTIC")
        else:
            print(f"{i:2d}: {token:15s} [{mask_status}]")
    print("-" * 60)
    
    # Create model with same architecture as training
    embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks = 512, 2048, 512, 8, 128, 10
    model = DiffusionModel(embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks, tokenizer, p_self_cond=0.5)
    
    print(f"Model parameters: {model.n_parameters/1e6:.2f}M")
    
    # Load pretrained weights
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint['state']['model'])
    print("✅ Loaded pretrained checkpoint")
    
    # Resize embeddings for new semantic tokens
    original_vocab_size = model.embedder.num_embeddings
    new_vocab_size = len(tokenizer)  # Use len(tokenizer) for actual vocab size after adding tokens
    
    print(f"📊 Vocabulary analysis:")
    print(f"   Original model vocab: {original_vocab_size}")
    print(f"   New tokenizer vocab: {new_vocab_size}")
    print(f"   Difference: +{new_vocab_size - original_vocab_size} tokens")
    
    if new_vocab_size != original_vocab_size:
        print(f"🔧 Resizing embeddings from {original_vocab_size} to {new_vocab_size}")
        
        # Get embedding dimension
        embed_dim = model.embedder.embed_dim
        print(f"   Embedding dimension: {embed_dim}")
        
        # 1. Resize input embeddings
        old_embedding_weights = model.embedder.embedding.weight.data
        new_embedding = nn.Embedding(new_vocab_size, embed_dim)
        
        # Copy old embeddings
        new_embedding.weight.data[:original_vocab_size] = old_embedding_weights
        
        # Initialize new token embeddings with small random values
        torch.nn.init.normal_(new_embedding.weight.data[original_vocab_size:], std=0.02)
        
        # Replace the embedding layer in the Embedder
        model.embedder.embedding = new_embedding
        model.embedder.num_embeddings = new_vocab_size
        
        # 2. Resize output projection layer (hidden_to_logits)
        print(f"🔧 Resizing output projection layer from {original_vocab_size} to {new_vocab_size}")
        
        # Get the hidden dimension
        hidden_dim = model.model.hidden_to_logits.in_features
        print(f"   Hidden dimension: {hidden_dim}")
        
        # Create new output layer
        old_output_weights = model.model.hidden_to_logits.weight.data
        old_output_bias = model.model.hidden_to_logits.bias.data if model.model.hidden_to_logits.bias is not None else None
        
        new_output_layer = nn.Linear(hidden_dim, new_vocab_size)
        
        # Copy old weights and biases
        new_output_layer.weight.data[:original_vocab_size] = old_output_weights
        if old_output_bias is not None:
            new_output_layer.bias.data[:original_vocab_size] = old_output_bias
        
        # Initialize new token projections with small random values
        torch.nn.init.normal_(new_output_layer.weight.data[original_vocab_size:], std=0.02)
        if new_output_layer.bias is not None:
            torch.nn.init.normal_(new_output_layer.bias.data[original_vocab_size:], std=0.02)
        
        # Replace the output layer
        model.model.hidden_to_logits = new_output_layer
        
        print("✅ Resized both input embeddings and output projection for semantic tokens")
    else:
        print(f"✅ Tokenizer and model vocab sizes match: {new_vocab_size}")
        print(f"   Embedding shape: {model.embedder.embedding.weight.shape}")
        print(f"   Output layer shape: {model.model.hidden_to_logits.weight.shape}") 
    
    # Apply LoRA with semantic token configuration
    lora_config = INSTRUCTION_LORA_CONFIG.copy()
    for component in lora_config:
        lora_config[component]["rank"] = args.lora_rank
        lora_config[component]["alpha"] = args.lora_alpha
        lora_config[component]["dropout"] = args.lora_dropout
    
    model = setup_lora_model(model, lora_config)
    
    # Setup training
    sampler = composer.utils.dist.get_sampler(tokenized_datasets)
    train_loader = DataLoader(tokenized_datasets, batch_size=BATCH_SIZE, sampler=sampler)
    
    # Optimizer - only for trainable parameters (LoRA + new embeddings)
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
            project=f"text-diffusion-instruction-lora-semantic",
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
                    "trainable_params": sum(p.numel() for p in trainable_params),
                    "semantic_tokens": True,
                    "vocab_size_original": original_vocab_size,
                    "vocab_size_new": new_vocab_size,
                },
                **vars(args)
            },
            name=f"semantic-lora-{model.n_parameters/1e6:.0f}M-r{args.lora_rank}",
            tags=["instruction-tuning", "lora", "text-diffusion", "semantic-tokens"],
            notes="Instruction finetuning with LoRA and semantic tokens ([Instruction], [Input], [Output])",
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
    run_name = f"semantic-lora-{model.n_parameters/1e6:.0f}M-r{args.lora_rank}"
    wandb_logger = WandBLogger(project="text-diffusion-instruction-lora-semantic", name=run_name, log_artifacts=False)
    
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
        save_filename=f"semantic_lora_r{args.lora_rank}_{'{batch:06d}'}ba_instruction_{model.n_parameters/1e6:.0f}M.pt",
        save_latest_filename="latest_semantic_lora",
        save_overwrite=True,
        save_num_checkpoints_to_keep=3,
        save_interval='2000ba',
        save_weights_only=True,
        algorithms=[FindUnused(), GradientClipping(clipping_type='norm', clipping_threshold=1.0)],
        device_train_microbatch_size=8
    )

    print(f"\n🚀 Starting semantic token instruction finetuning")
    print(f"Dataset: {args.dataset} ({len(dataset)} examples)")
    print(f"Semantic structure: [CLS] [Instruction] ... [SEP] [Input] ... [SEP] [Output] ...")
    print(f"Epochs: {EPOCHS}")
    print(f"Total iterations: {n_iters}")
    print(f"Warmup iterations: {warmup_iters}")
    print(f"Vocabulary size: {original_vocab_size} → {new_vocab_size} (+{new_vocab_size - original_vocab_size} semantic tokens)")
    print("=" * 70)
    
    trainer.fit()
    
    # Save final LoRA weights with semantic token info
    final_path = os.path.join(OUTPUT_DIR, f"final_semantic_lora_r{args.lora_rank}_instruction_{model.n_parameters/1e6:.0f}M.pt")
    torch.save({
        'state': {'model': model.state_dict()},
        'lora_config': lora_config,
        'tokenizer_config': {
            'vocab_size': new_vocab_size,
            'semantic_tokens': ['[Instruction]', '[/instruction]', '[Input]', '[/input]', '[Output]', '[/output]'],
            'original_vocab_size': original_vocab_size
        },
        'args': vars(args)
    }, final_path)
    
    wandb.finish()
    print("\n" + "=" * 70)
    print("✅ Semantic token instruction finetuning completed!")
    print(f"📁 Final checkpoint: {final_path}")
    print(f"🎯 Model now understands enhanced semantic structure:")
    print(f"   [Instruction]...[/instruction] → Task description boundaries")
    print(f"   [Input]...[/input] → Context/input data boundaries") 
    print(f"   [Output]...[/output] → Expected response boundaries")
    print(f"   [SEP] → End of sequence marker")
    print("=" * 70)


if __name__ == "__main__":
    main()