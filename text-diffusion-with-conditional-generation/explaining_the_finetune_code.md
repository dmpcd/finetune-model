# 📚 Complete Guide: Understanding `instruction_finetune_lora_semantic.py`

> **A comprehensive, step-by-step explanation of the instruction finetuning code for text diffusion models using LoRA and semantic tokens**

---

## 📖 Table of Contents

1. [Overview & Purpose](#1-overview--purpose)
2. [High-Level Architecture](#2-high-level-architecture)
3. [Prerequisites & Dependencies](#3-prerequisites--dependencies)
4. [Code Structure Breakdown](#4-code-structure-breakdown)
5. [Detailed Component Analysis](#5-detailed-component-analysis)
6. [Training Pipeline Flow](#6-training-pipeline-flow)
7. [Advanced Concepts](#7-advanced-concepts)
8. [Common Issues & Solutions](#8-common-issues--solutions)
9. [Performance Optimization](#9-performance-optimization)

---

## 1. Overview & Purpose

### 🎯 What Does This Code Do?

This script performs **instruction finetuning** on a pre-trained text diffusion model using two advanced techniques:

1. **LoRA (Low-Rank Adaptation)**: Efficient parameter-efficient finetuning
2. **Semantic Tokens**: Special tokens that help the model understand instruction structure

### 🎭 The Problem It Solves

Traditional text diffusion models generate text unconditionally (random output). This code teaches the model to:
- Follow instructions (e.g., "Write a poem about cats")
- Use context/input (e.g., "Translate: Hello" → "Hola")
- Generate appropriate outputs based on structured prompts

### 🏆 Key Features

- **Parameter Efficient**: Only trains ~21% of model parameters using LoRA
- **Semantic Structure**: Uses special tokens `[Instruction]`, `[Input]`, `[Output]` for clear task definition
- **Smart Masking**: Only trains on the output part, not the instruction/input
- **Production Ready**: Includes WandB logging, checkpointing, mixed precision training

---

## 2. High-Level Architecture

### 🏗️ System Architecture Diagram

```mermaid
graph TB
    A[Alpaca Dataset] --> B[Tokenizer with Semantic Tokens]
    B --> C[Dataset Processing]
    C --> D[Masked Labels Creation]
    D --> E[DataLoader]
    
    F[Pre-trained Checkpoint] --> G[DiffusionModel]
    G --> H[Vocabulary Resize]
    H --> I[LoRA Application]
    
    E --> J[Training Loop]
    I --> J
    J --> K[Optimizer AdamW]
    J --> L[LR Scheduler]
    J --> M[Gradient Clipping]
    
    K --> N[Checkpoints]
    L --> N
    M --> N
    
    J --> O[WandB Logging]
    J --> P[Text Generation]
    J --> Q[Plotting]
    
    style A fill:#e1f5ff
    style G fill:#ffe1e1
    style I fill:#e1ffe1
    style J fill:#ffe1ff
    style N fill:#fff4e1
```

### 🔄 Training Flow Diagram

```mermaid
sequenceDiagram
    participant User
    participant Script
    participant Tokenizer
    participant Model
    participant LoRA
    participant Trainer
    participant WandB
    
    User->>Script: Run with arguments
    Script->>Tokenizer: Add semantic tokens
    Script->>Model: Load checkpoint
    Model->>Model: Resize embeddings
    Model->>LoRA: Apply LoRA layers
    Script->>Trainer: Initialize Composer
    
    loop Training Iterations
        Trainer->>Model: Forward pass
        Model->>Trainer: Compute loss
        Trainer->>LoRA: Update LoRA weights
        Trainer->>WandB: Log metrics
    end
    
    Trainer->>Script: Save checkpoint
    Script->>User: Training complete
```

---

## 3. Prerequisites & Dependencies

### 📦 Required Libraries

```python
# Core Deep Learning
import torch                    # PyTorch for deep learning
from torch import nn            # Neural network modules
from torch.utils.data import DataLoader  # Data loading utilities

# Diffusion Model Components
from continous_diffusion.diffusion import DiffusionModel
from continous_diffusion.lora import (
    apply_lora_to_model,        # Apply LoRA to model layers
    INSTRUCTION_LORA_CONFIG,    # Pre-configured LoRA settings
    print_lora_info,            # Display LoRA statistics
    count_trainable_params      # Count trainable parameters
)

# Training Infrastructure
import composer                 # MosaicML Composer for training
from composer.loggers import WandBLogger  # Weights & Biases integration
from composer.algorithms import GradientClipping  # Gradient clipping

# Data & Tokenization
from datasets import load_dataset  # HuggingFace datasets
from transformers import AutoTokenizer  # BERT tokenizer

# Monitoring & Logging
import wandb                    # Experiment tracking
from wandb_config import WANDB_CONFIG, LOG_FREQUENCIES

# Utilities
import os, sys, argparse
from typing import Dict, Any
```

### 🎓 Conceptual Prerequisites

**You should understand:**
1. **Transformers**: Attention mechanism, embeddings
2. **Diffusion Models**: Forward/reverse diffusion process
3. **Transfer Learning**: Pre-training + finetuning
4. **LoRA**: Low-rank matrix factorization for efficient training
5. **PyTorch**: Basic neural network operations

---

## 4. Code Structure Breakdown

### 📂 File Organization

```
instruction_finetune_lora_semantic.py
├── Imports (lines 1-30)
├── setup_semantic_tokenizer() (lines 32-65)
├── load_instruction_dataset() (lines 67-100)
├── setup_lora_model() (lines 102-125)
└── main() (lines 127-523)
    ├── Argument Parsing
    ├── Tokenizer Setup
    ├── Dataset Loading
    ├── Tokenization Function
    ├── Model Loading
    ├── Vocabulary Resizing
    ├── LoRA Application
    ├── Training Setup
    └── Training Execution
```

---

## 5. Detailed Component Analysis

### 🔤 Component 1: Semantic Tokenizer Setup

#### Purpose
Add special tokens to help the model understand instruction structure.

#### Code Analysis

```python
def setup_semantic_tokenizer():
    """
    Setup tokenizer with semantic special tokens for instruction identification.
    Adds [Instruction], [Input], [Output] tokens for clear semantic separation.
    """
    # Load base BERT tokenizer (30,522 tokens)
    tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    
    # Define semantic tokens with closing tags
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
    
    # Add tokens to tokenizer (increases vocab size)
    num_added = tokenizer.add_special_tokens(semantic_tokens)
    
    return tokenizer
```

#### Key Points

1. **Base Tokenizer**: BERT has 30,522 tokens
2. **New Tokens**: Adds 6 semantic tokens → 30,528 total
3. **Why BERT?**: Good subword tokenization, widely used
4. **Closing Tags**: Help define exact boundaries of each section

#### Visual Representation

```
Before:
[CLS] write a poem about cats [SEP]

After with Semantic Tokens:
[CLS] [Instruction] write a poem about cats [/instruction] [Output] ...generated poem... [/output] [SEP]
```

---

### 📊 Component 2: Dataset Loading & Formatting

#### Purpose
Load the Alpaca instruction dataset and format it with semantic tokens.

#### Code Analysis

```python
def load_instruction_dataset(dataset_name: str = "tatsu-lab/alpaca", 
                            max_samples: int = 50000):
    """
    Load and prepare instruction-following dataset with semantic token formatting.
    """
    # Load Alpaca dataset (52,002 examples)
    dataset = load_dataset("tatsu-lab/alpaca")['train']
    
    # Limit to max_samples (default: 50,000)
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    def format_alpaca_semantic(example):
        """Transform raw example into semantic token format"""
        instruction = example['instruction'].strip()
        inp = example.get('input', '').strip()
        output = example['output'].strip()
        
        # Format with semantic tokens
        if example['input']:
            # Has both instruction and input
            text = f"[CLS] [Instruction] {instruction} [/instruction] [Input] {inp} [/input] [Output] {output}[/output][SEP]"
        else:
            # Only instruction, no input
            text = f"[CLS] [Instruction] {instruction} [/instruction] [Output] {output}[/output][SEP]"
        
        return {"text": text}
    
    # Apply formatting to all examples
    dataset = dataset.map(format_alpaca_semantic)
    
    return dataset
```

#### Example Transformation

**Raw Alpaca Example:**
```json
{
    "instruction": "Give three tips for staying healthy.",
    "input": "",
    "output": "1. Eat a balanced diet. 2. Exercise regularly. 3. Get enough sleep."
}
```

**After Formatting:**
```
[CLS] [Instruction] Give three tips for staying healthy. [/instruction] [Output] 1. Eat a balanced diet. 2. Exercise regularly. 3. Get enough sleep.[/output][SEP]
```

#### Why This Format?

1. **Clear Boundaries**: Model knows where instruction ends, output begins
2. **Consistent Structure**: All examples follow same pattern
3. **Training Signal**: Can mask instruction, only train on output
4. **Inference Ready**: Same format during generation

---

### 🎯 Component 3: Smart Label Masking

#### Purpose
Create training labels that only compute loss on the output portion, not the instruction/input.

#### Code Analysis

```python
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
        
        # Create labels (initially same as input_ids)
        labels = input_ids.copy()
        
        # Find semantic token positions
        output_token_id = tokenizer.convert_tokens_to_ids('[Output]')
        output_end_token_id = tokenizer.convert_tokens_to_ids('[/output]')
        
        # Locate [Output] and [/output] positions
        output_positions = [i for i, token_id in enumerate(input_ids) 
                          if token_id == output_token_id]
        output_end_positions = [i for i, token_id in enumerate(input_ids) 
                              if token_id == output_end_token_id]
        
        if output_positions and output_end_positions:
            output_start_pos = output_positions[0]
            output_end_pos = output_end_positions[0]
            
            # Training region: after [Output], before [/output]
            response_start_idx = output_start_pos + 1
            response_end_idx = output_end_pos
            
            # Mask everything before response
            for i in range(response_start_idx):
                labels[i] = -100  # -100 = ignore in loss calculation
            
            # Mask everything after response
            for i in range(response_end_idx, len(labels)):
                labels[i] = -100
        
        batch_input_ids.append(input_ids)
        batch_labels.append(labels)
        batch_attention_mask.append(attention_mask)
    
    # Pad sequences to max_length (256)
    # ... padding code ...
    
    return {
        'input_ids': padded_input_ids,
        'labels': padded_labels,
        'attention_mask': padded_attention_mask
    }
```

#### Masking Visualization

```
Token:      [CLS] [Instruction] Give three tips [/instruction] [Output] Tip 1... [/output] [SEP] [PAD]
Label:       -100      -100      -100  -100  -100     -100       -100    32   ...   -100    -100  -100
Training:      ❌        ❌        ❌    ❌    ❌       ❌         ❌      ✅   ...    ❌      ❌    ❌
```

#### Why Masking?

1. **Focus Learning**: Model only learns to generate outputs, not repeat instructions
2. **Efficiency**: Don't waste computation on known text
3. **Better Results**: Model specializes in output generation
4. **Standard Practice**: Similar to causal language modeling

---

### 🧠 Component 4: Model Loading & Vocabulary Resizing

#### Purpose
Load pre-trained model and expand vocabulary for new semantic tokens.

#### Code Analysis

```python
# Create model architecture
embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks = 512, 2048, 512, 8, 128, 10
model = DiffusionModel(embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks, 
                       tokenizer, p_self_cond=0.5)

# Load pretrained checkpoint
CHECKPOINT_PATH = "./checkpoints_lr1e-4_fineweb/it010000_0f_1epoch460.19M.pt"
checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
model.load_state_dict(checkpoint['state']['model'])

# Get vocabulary sizes
original_vocab_size = model.embedder.num_embeddings  # 30,522
new_vocab_size = len(tokenizer)  # 30,528 (after adding tokens)

if new_vocab_size != original_vocab_size:
    print(f"🔧 Resizing embeddings from {original_vocab_size} to {new_vocab_size}")
    
    # 1. Resize INPUT embeddings
    embed_dim = model.embedder.embed_dim  # 512
    old_embedding_weights = model.embedder.embedding.weight.data
    new_embedding = nn.Embedding(new_vocab_size, embed_dim)
    
    # Copy old embeddings
    new_embedding.weight.data[:original_vocab_size] = old_embedding_weights
    
    # Initialize new token embeddings randomly
    torch.nn.init.normal_(new_embedding.weight.data[original_vocab_size:], std=0.02)
    
    # Replace embedding layer
    model.embedder.embedding = new_embedding
    model.embedder.num_embeddings = new_vocab_size
    
    # 2. Resize OUTPUT projection layer
    hidden_dim = model.model.hidden_to_logits.in_features  # 2048
    old_output_weights = model.model.hidden_to_logits.weight.data
    old_output_bias = model.model.hidden_to_logits.bias.data
    
    new_output_layer = nn.Linear(hidden_dim, new_vocab_size)
    
    # Copy old weights
    new_output_layer.weight.data[:original_vocab_size] = old_output_weights
    new_output_layer.bias.data[:original_vocab_size] = old_output_bias
    
    # Initialize new token projections
    torch.nn.init.normal_(new_output_layer.weight.data[original_vocab_size:], std=0.02)
    torch.nn.init.normal_(new_output_layer.bias.data[original_vocab_size:], std=0.02)
    
    # Replace output layer
    model.model.hidden_to_logits = new_output_layer
```

#### Why Resize Both Layers?

```mermaid
graph LR
    A[Input Token IDs] --> B[Embedding Layer<br/>30522→30528]
    B --> C[Transformer Blocks]
    C --> D[Output Layer<br/>30522→30528]
    D --> E[Logits for each token]
    
    style B fill:#ffe1e1
    style D fill:#ffe1e1
```

**Both layers must match vocabulary size:**
1. **Input Embeddings**: Convert token IDs → vectors (30528 tokens → 512-dim vectors)
2. **Output Layer**: Convert vectors → logits (2048-dim vectors → 30528 logits)

**Initialization Strategy:**
- Old tokens: Keep pretrained weights (preserve knowledge)
- New tokens: Random initialization (will be learned during finetuning)

---

### 🎛️ Component 5: LoRA Application

#### Purpose
Make model trainable with minimal parameters using Low-Rank Adaptation.

#### What is LoRA?

**LoRA factorizes weight updates into low-rank matrices:**

```
Traditional: W_new = W_old + ΔW        (all parameters updated)
LoRA:       W_new = W_old + A×B        (only A and B trained)

Where:
- W_old: Frozen pretrained weights (e.g., 2048×2048)
- A: Trainable matrix (2048×16)
- B: Trainable matrix (16×2048)
- Rank: 16 (much smaller than 2048)
```

#### Code Analysis

```python
# LoRA configuration
INSTRUCTION_LORA_CONFIG = {
    "attention": {
        "target_modules": ["W_qkv", "W_out"],  # Apply to attention layers
        "rank": 16,
        "alpha": 16.0,
        "dropout": 0.1
    },
    "feedforward": {
        "target_modules": ["feedforward.0", "feedforward.2"],  # Apply to FFN layers
        "rank": 16,
        "alpha": 16.0,
        "dropout": 0.1
    }
}

# Apply LoRA to model
model = setup_lora_model(model, lora_config)
```

#### LoRA Architecture

```mermaid
graph TB
    A[Input x] --> B[Frozen Linear Layer W]
    A --> C[LoRA Path]
    
    C --> D[Linear A<br/>2048→16]
    D --> E[Dropout]
    E --> F[Linear B<br/>16→2048]
    F --> G[Scale by α/r]
    
    B --> H[Add]
    G --> H
    H --> I[Output]
    
    style B fill:#e1e1e1
    style D fill:#e1ffe1
    style F fill:#e1ffe1
```

#### Parameter Comparison

**Without LoRA (Full Finetuning):**
```
Total parameters: 475,824,711
Trainable: 475,824,711 (100%)
```

**With LoRA (Rank=16):**
```
Total parameters: 475,824,711
Trainable: 102,597,191 (21.6%)
LoRA parameters: Only ~7M (1.5%)
Reduction: 78.4%
```

#### Why LoRA is Powerful

1. **Memory Efficient**: Train only 21.6% of parameters
2. **Fast Training**: Fewer gradients to compute
3. **Performance**: Often matches full finetuning
4. **Modularity**: Can swap LoRA adapters for different tasks

---

### 🚀 Component 6: Training Setup

#### Optimizer Configuration

```python
# Only train LoRA parameters + new embeddings
trainable_params = [p for p in model.parameters() if p.requires_grad]

optimizer = torch.optim.AdamW(
    trainable_params,
    lr=5e-4,              # Learning rate
    betas=(0.9, 0.95),    # Adam momentum parameters
    eps=1e-8,             # Numerical stability
    weight_decay=0.01     # L2 regularization
)
```

#### Learning Rate Schedule

```python
# Calculate iterations
iters_per_epoch = len(train_loader)  # ~1563 batches/epoch
n_iters = iters_per_epoch * 3        # 4689 total iterations
warmup_iters = int(n_iters * 0.1)    # 468 warmup iterations

# Create schedulers
warmup_scheduler = LinearLR(
    optimizer, 
    start_factor=0.1,    # Start at 10% of lr
    end_factor=1.0,      # End at 100% of lr
    total_iters=warmup_iters
)

cosine_scheduler = CosineAnnealingLR(
    optimizer, 
    T_max=n_iters - warmup_iters,  # Remaining iterations
    eta_min=lr * 0.1                # Minimum lr (10% of original)
)

# Combine schedulers
lr_scheduler = SequentialLR(
    optimizer, 
    schedulers=[warmup_scheduler, cosine_scheduler], 
    milestones=[warmup_iters]
)
```

#### Learning Rate Visualization

```
Learning Rate Schedule:

5e-4 |           ╱────────╲
     |          ╱          ╲
     |         ╱            ╲
     |        ╱              ╲___
     |       ╱
5e-5 |______╱                    ───
     |
     0    468              4689
     └─────┴─────────────────┴───────► Iterations
      Warmup    Cosine Decay
```

#### Why This Schedule?

1. **Warmup**: Prevents instability at start (large gradients)
2. **Cosine Decay**: Smooth decrease for fine convergence
3. **Minimum LR**: Prevents premature convergence

---

### 🎪 Component 7: Composer Training Setup

#### Purpose
Use MosaicML Composer for professional training with advanced features.

#### Code Analysis

```python
trainer = composer.Trainer(
    # Core components
    model=model,
    train_dataloader=train_loader,
    eval_dataloader=None,
    
    # Training duration
    max_duration='4689ba',  # ba = batches
    
    # Hardware
    device='gpu',
    precision='amp_bf16',   # Mixed precision (BFloat16)
    device_train_microbatch_size=8,  # Gradient accumulation
    
    # Optimization
    optimizers=optimizer,
    schedulers=lr_scheduler,
    step_schedulers_every_batch=True,
    
    # Callbacks for monitoring
    callbacks=[
        PlottingData(500, model),        # Plot every 500 batches
        SchedulerUpdater(500, model),    # Update noise schedule
        WriteText(1000, model, OUTPUT_DIR),  # Generate text
        WandbLogger(50)                  # Log to WandB
    ],
    
    # Logging
    loggers=[wandb_logger],
    run_name=f"semantic-lora-460M-r16",
    
    # Checkpointing
    save_folder=OUTPUT_DIR,
    save_filename="semantic_lora_r16_{batch:06d}ba_instruction_460M.pt",
    save_latest_filename="latest_semantic_lora",
    save_interval='2000ba',              # Save every 2000 batches
    save_num_checkpoints_to_keep=3,     # Keep only 3 checkpoints
    save_weights_only=True,
    save_overwrite=True,
    
    # Algorithms
    algorithms=[
        FindUnused(),                           # Handle unused parameters
        GradientClipping(clipping_type='norm', 
                        clipping_threshold=1.0)  # Prevent exploding gradients
    ]
)
```

#### Training Features Explained

**1. Mixed Precision (BFloat16)**
- Speeds up training 2-3x
- Reduces memory usage ~50%
- Maintains numerical stability

**2. Gradient Accumulation**
- `device_train_microbatch_size=8`: Process 8 samples at a time
- `BATCH_SIZE=32`: Effective batch size
- Accumulate gradients across 4 microbatches (32/8)

**3. Gradient Clipping**
- Prevents exploding gradients
- Clips gradient norm to 1.0
- Essential for stable training

**4. Checkpointing Strategy**
- Save every 2000 batches (every ~1.3 hours)
- Keep only 3 checkpoints (save disk space)
- Save final checkpoint at end

---

## 6. Training Pipeline Flow

### 🔄 Complete Training Flow

```mermaid
graph TD
    A[Start Training] --> B[Load Batch]
    B --> C[Tokenize Text]
    C --> D[Create Masked Labels]
    D --> E[Forward Pass]
    
    E --> F{Diffusion Process}
    F --> G[Add Noise to Embeddings]
    G --> H[Sample Timestep]
    H --> I[Transformer Processing]
    I --> J[Predict Clean Embeddings]
    
    J --> K[Compute Loss]
    K --> L{Masked Tokens?}
    L -->|Yes| M[Ignore in Loss]
    L -->|No| N[Include in Loss]
    
    M --> O[Backward Pass]
    N --> O
    O --> P[Gradient Clipping]
    P --> Q[Optimizer Step]
    Q --> R[LR Scheduler Step]
    
    R --> S{Checkpoint Time?}
    S -->|Yes| T[Save Model]
    S -->|No| U[Log Metrics]
    
    T --> V{More Batches?}
    U --> V
    V -->|Yes| B
    V -->|No| W[Training Complete]
    
    style F fill:#ffe1ff
    style K fill:#e1f5ff
    style T fill:#fff4e1
```

### 📊 Training Loop Pseudocode

```python
# Simplified training loop (handled by Composer)
for epoch in range(EPOCHS):
    for batch in train_loader:
        # 1. Get data
        input_ids = batch['input_ids']      # Shape: [32, 256]
        labels = batch['labels']            # Shape: [32, 256] (with -100 for masked)
        
        # 2. Forward pass
        embeddings = model.embedder(input_ids)
        
        # Add noise (diffusion forward process)
        t = sample_timesteps()              # Random timesteps
        sigma = t.to(device)
        noised_embeddings = embeddings + sigma * noise
        
        # Model predicts clean embeddings
        predicted = model(noised_embeddings, sigma)
        
        # 3. Compute loss (only on non-masked tokens)
        loss = compute_loss(predicted, labels, mask=(labels != -100))
        
        # 4. Backward pass
        loss.backward()
        
        # 5. Gradient clipping
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
        
        # 6. Optimizer step
        optimizer.step()
        optimizer.zero_grad()
        
        # 7. Update learning rate
        lr_scheduler.step()
        
        # 8. Log metrics
        if step % 50 == 0:
            wandb.log({'loss': loss, 'lr': current_lr})
        
        # 9. Save checkpoint
        if step % 2000 == 0:
            save_checkpoint(model, step)
```

---

## 7. Advanced Concepts

### 🌊 Diffusion Process Explained

#### Forward Diffusion (Training)

```python
# Add noise to clean embeddings
noised = clean_embeddings + sigma * noise

# Model learns to predict clean from noisy
predicted_clean = model(noised, sigma)

# Loss: how well can model recover clean?
loss = ||predicted_clean - clean_embeddings||²
```

#### Reverse Diffusion (Inference)

```python
# Start with pure noise
x = torch.randn(...)

# Iteratively denoise
for t in timesteps:
    x = denoise_step(x, t)

# Final x is generated text
```

### 🎯 Why Semantic Tokens Work

**Problem**: Model doesn't know task structure
```
Input: "Translate Hello to Spanish Hola"
Model: Confused - what's instruction vs output?
```

**Solution**: Add structure
```
Input: "[Instruction] Translate Hello to Spanish [Output] Hola"
Model: Clear! Generate after [Output] token
```

### 📈 Loss Function Deep Dive

```python
def compute_loss(predicted_embeddings, target_tokens, masking):
    """
    Compute cross-entropy loss with masking
    """
    # Convert embeddings to logits (probabilities over vocab)
    logits = model.hidden_to_logits(predicted_embeddings)
    # Shape: [batch, seq_len, vocab_size]
    
    # Cross-entropy loss
    loss = F.cross_entropy(
        logits.view(-1, vocab_size),  # Flatten
        target_tokens.view(-1),        # Flatten
        reduction='none'
    )
    # Shape: [batch * seq_len]
    
    # Apply masking (ignore -100 tokens)
    loss = loss.view(batch_size, seq_len)
    masked_loss = loss * masking.float()
    
    # Average over valid tokens only
    return masked_loss.sum() / masking.sum()
```

---

## 8. Common Issues & Solutions

### ❌ Issue 1: Vocabulary Size Mismatch

**Error:**
```
RuntimeError: CUDA error: device-side assert triggered
Assertion `cur_target >= 0 && cur_target < n_classes` failed
```

**Cause:** Model output layer expects 30,522 tokens, but tokenizer has 30,528

**Solution:** Resize both input and output layers
```python
# Must resize BOTH layers
model.embedder.embedding = new_embedding_layer    # Input
model.model.hidden_to_logits = new_output_layer   # Output
```

### ❌ Issue 2: Out of Memory (OOM)

**Solutions:**
1. Reduce batch size: `BATCH_SIZE = 16`
2. Reduce sequence length: `max_length=128`
3. Reduce microbatch size: `device_train_microbatch_size=4`
4. Enable gradient checkpointing

### ❌ Issue 3: Slow Training

**Solutions:**
1. Use mixed precision: `precision='amp_bf16'`
2. Increase batch size (if memory allows)
3. Use multiple GPUs
4. Reduce save frequency

### ❌ Issue 4: Loss Not Decreasing

**Checks:**
1. Learning rate too high/low?
2. Are LoRA parameters actually trainable?
3. Is masking correct (not masking all tokens)?
4. Gradient clipping too aggressive?

---

## 9. Performance Optimization

### ⚡ Speed Optimizations

**1. Mixed Precision Training**
```python
precision='amp_bf16'  # 2-3x faster, 50% memory reduction
```

**2. Optimal Batch Size**
```python
# Find maximum that fits in memory
BATCH_SIZE = 32  # Good balance
device_train_microbatch_size = 8  # Gradient accumulation
```

**3. DataLoader Workers**
```python
train_loader = DataLoader(
    dataset, 
    batch_size=32,
    num_workers=4,      # Parallel data loading
    pin_memory=True,    # Faster CPU→GPU transfer
    persistent_workers=True  # Keep workers alive
)
```

### 💾 Memory Optimizations

**1. Gradient Checkpointing**
```python
model.gradient_checkpointing_enable()  # Trade compute for memory
```

**2. Smaller LoRA Rank**
```python
rank = 8  # Instead of 16 (half the parameters)
```

**3. Shorter Sequences**
```python
max_length = 128  # Instead of 256
```

### 📊 Training Time Estimates

**Configuration:**
- Model: 460M parameters
- LoRA rank: 16
- Batch size: 32
- GPU: A100 (40GB)

**Estimates:**
- Per batch: ~2.7 seconds
- Per epoch: ~1.2 hours
- Full training (3 epochs): ~3.5 hours

---

## 10. Key Takeaways

### ✅ What You Learned

1. **Instruction Finetuning**: Teach models to follow instructions
2. **LoRA**: Efficient finetuning with 21% of parameters
3. **Semantic Tokens**: Structure data for better learning
4. **Smart Masking**: Only train on relevant parts
5. **Production Pipeline**: Complete training infrastructure

### 🎯 Best Practices

1. **Always resize vocab**: Both input and output layers
2. **Use LoRA**: For efficient finetuning
3. **Mask intelligently**: Only train on outputs
4. **Monitor training**: WandB, checkpoints, logs
5. **Start small**: Test with few samples first

### 🚀 Next Steps

1. **Experiment**: Try different datasets
2. **Optimize**: Tune hyperparameters
3. **Evaluate**: Test on held-out data
4. **Deploy**: Use finetuned model for inference
5. **Iterate**: Improve based on results

---

## 📚 References

1. **LoRA Paper**: [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
2. **Diffusion Paper**: [Continuous Diffusion for Categorical Data](https://arxiv.org/abs/2211.15089)
3. **Alpaca Dataset**: [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca)
4. **Composer Framework**: [MosaicML Composer](https://docs.mosaicml.com/)
5. **WandB**: [Weights & Biases](https://wandb.ai/)

---

## 🎓 Glossary

- **LoRA**: Low-Rank Adaptation - efficient finetuning method
- **Semantic Tokens**: Special tokens marking text structure
- **Masking**: Ignoring certain tokens in loss computation
- **Diffusion**: Noise-based generative process
- **Mixed Precision**: Using lower precision (FP16/BF16) for speed
- **Gradient Accumulation**: Simulating larger batch sizes
- **Checkpoint**: Saved model state for recovery/inference

---

**Created**: October 2, 2025  
**Author**: Documentation for `instruction_finetune_lora_semantic.py`  
**Version**: 1.0  

---

*This documentation provides a complete understanding of the instruction finetuning code. For questions or issues, refer to the code comments or raise an issue in the repository.*
