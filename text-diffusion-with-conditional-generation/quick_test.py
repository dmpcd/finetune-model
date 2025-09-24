#!/usr/bin/env python3

# Simple test for the step-by-step conditional generation
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer
import torch.nn.functional as F
from continous_diffusion import DiffusionModel

print("🔧 Starting simple test...")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🎯 Using device: {device}")

# Create model
embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks = 64, 256, 1024, 16, 64, 8

model = DiffusionModel(
    embed_dim=embed_dim,
    hidden_dim=hidden_dim, 
    qkv_dim=qkv_dim,
    num_heads=num_heads,
    cond_dim=cond_dim,
    n_blocks=n_blocks,
    tokenizer=tokenizer,
    p_self_cond=0.4,
    p_mask_cond=0.1,
    p_mask=1,
    prefix=0
).to(device)

# Load checkpoint
import os
if os.path.exists("checkpoints/latest"):
    print("✅ Loading checkpoint...")
    checkpoint = torch.load("checkpoints/latest", map_location=device, weights_only=False)
    if 'state' in checkpoint and 'model' in checkpoint['state']:
        model_state_dict = checkpoint['state']['model']
        model.load_state_dict(model_state_dict)
        print("🎉 Checkpoint loaded!")

print(f"📊 Model embed_dim: {model.embedder.embed_dim}")

def test_step_by_step():
    prompt = "Once upon a time"
    continuation_length = 16
    num_steps = 20
    
    print(f"\n🧪 Testing with prompt: '{prompt}'")
    
    model_device = next(model.parameters()).device
    model.eval()
    
    # Tokenize prompt
    prompt_tokens = tokenizer(
        prompt, 
        return_tensors="pt", 
        truncation=True,
        max_length=32
    )['input_ids'].to(model_device)
    
    prompt_length = prompt_tokens.shape[1]
    total_length = prompt_length + continuation_length
    
    print(f"🔢 Prompt length: {prompt_length}")
    print(f"🎯 Total length: {total_length}")
    
    show_steps = [0, 5, 10, 15, num_steps-1]
    step_outputs = {}
    
    with torch.no_grad():
        # Convert prompt to embeddings
        prompt_embeddings = model.embedder(prompt_tokens)
        print(f"✅ Prompt embeddings: {prompt_embeddings.shape}")
        
        # Create noise for continuation
        continuation_noise = torch.randn(
            1, continuation_length, model.embedder.embed_dim, 
            device=model_device
        )
        print(f"🎲 Continuation noise: {continuation_noise.shape}")
        
        # Combine
        x = torch.cat([prompt_embeddings, continuation_noise], dim=1)
        print(f"🔗 Combined: {x.shape}")
        
        # Create mask
        mask = torch.zeros(1, total_length, dtype=torch.bool, device=model_device)
        mask[:, :prompt_length] = True
        print(f"🎭 Mask: preserve {mask.sum().item()}, denoise {(~mask).sum().item()}")
        
        # Initial state
        if 0 in show_steps:
            step_outputs[0] = "Step 0: Initial random noise"
            print("✅ Step 0 logged")
        
        # Diffusion steps
        print(f"\n🔄 Running {num_steps} diffusion steps...")
        
        for i in range(num_steps):
            t = torch.full((1,), (num_steps - i) / num_steps, device=model_device)
            
            # Get model prediction
            pred = model.model(x, t)
            
            # Update only continuation part
            if i < num_steps - 1:
                dt = 1.0 / num_steps
                x = torch.where(
                    mask.unsqueeze(-1).expand(-1, -1, model.embedder.embed_dim),
                    x,
                    x - dt * pred
                )
            
            # Capture steps
            if i in show_steps and i > 0:
                try:
                    # Convert embeddings to tokens via cosine similarity
                    current_embeddings = x[:, prompt_length:]
                    embedding_weights = model.embedder.embedding.weight
                    
                    # Normalize
                    norm_embeddings = F.normalize(current_embeddings, p=2, dim=-1)
                    norm_weights = F.normalize(embedding_weights, p=2, dim=-1)
                    
                    # Find best tokens
                    similarities = torch.matmul(norm_embeddings, norm_weights.t())
                    best_tokens = torch.argmax(similarities, dim=-1)
                    
                    # Combine with prompt
                    prompt_only = prompt_tokens[0]
                    full_tokens = torch.cat([prompt_only, best_tokens[0]], dim=0)
                    text_i = tokenizer.decode(full_tokens, skip_special_tokens=True)
                    step_outputs[i] = text_i
                    print(f"✅ Step {i} captured")
                except Exception as e:
                    step_outputs[i] = f"Step {i}: Error - {str(e)}"
                    print(f"⚠️ Step {i} failed: {e}")
        
        # Final output
        try:
            final_embeddings = x[:, prompt_length:]
            embedding_weights = model.embedder.embedding.weight
            
            norm_final_embeddings = F.normalize(final_embeddings, p=2, dim=-1)
            norm_weights = F.normalize(embedding_weights, p=2, dim=-1)
            
            final_similarities = torch.matmul(norm_final_embeddings, norm_weights.t())
            final_best_tokens = torch.argmax(final_similarities, dim=-1)
            
            prompt_only = prompt_tokens[0]
            full_final_tokens = torch.cat([prompt_only, final_best_tokens[0]], dim=0)
            
            full_story = tokenizer.decode(full_final_tokens, skip_special_tokens=True)
            step_outputs[num_steps-1] = full_story
            print(f"✅ Final step captured")
            
        except Exception as e:
            print(f"❌ Final step failed: {e}")
            return
        
        # Display results
        print(f"\n🌊 STEP-BY-STEP RESULTS:")
        print("=" * 50)
        
        for step in sorted(step_outputs.keys()):
            if step == 0:
                print(f"🎲 Step {step}: {step_outputs[step]}")
            elif step == num_steps-1:
                print(f"✨ Step {step} (Final): {step_outputs[step]}")
            else:
                print(f"🔄 Step {step}: {step_outputs[step]}")
            print("-" * 30)
        
        print("=" * 50)
        print("✅ Test completed successfully!")

# Run test
test_step_by_step()
