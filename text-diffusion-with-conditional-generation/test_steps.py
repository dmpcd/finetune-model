#!/usr/bin/env python3

# Quick test for step-by-step functionality
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer
from continous_diffusion import DiffusionModel

print("🔧 Loading model and tokenizer...")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})

device = "cuda" if torch.cuda.is_available() else "cpu"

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
    else:
        model.load_state_dict(checkpoint)
        print("🎉 Checkpoint loaded!")

print(f"📊 Model parameters: {model.n_parameters/1e6:.2f}M")
print(f"📐 Embed dim: {model.embedder.embed_dim}")

def test_step_by_step(model, tokenizer, prompt="Once upon a time", continuation_length=16, num_steps=20):
    """Test the step-by-step generation"""
    
    print(f"\n🧪 Testing Step-by-Step Generation")
    print(f"📝 Prompt: '{prompt}'")
    
    model_device = next(model.parameters()).device
    
    # Tokenize prompt
    prompt_tokens = tokenizer(
        prompt, 
        return_tensors="pt", 
        truncation=True,
        max_length=32
    )['input_ids'].to(model_device)
    
    prompt_length = prompt_tokens.shape[1]
    total_length = prompt_length + continuation_length
    
    print(f"🔢 Prompt length: {prompt_length} tokens")
    print(f"🎯 Total target length: {total_length} tokens")
    print(f"📊 Embed dim: {model.embedder.embed_dim}")
    
    show_steps = [0, 5, 10, 15, num_steps-1]
    step_outputs = {}
    
    with torch.no_grad():
        # Step 1: Convert prompt to clean embeddings
        prompt_embeddings = model.embedder(prompt_tokens)
        print(f"✅ Prompt embeddings shape: {prompt_embeddings.shape}")
        
        # Step 2: Create noise for continuation
        continuation_noise = torch.randn(
            1, continuation_length, model.embedder.embed_dim, 
            device=model_device
        )
        print(f"🎲 Continuation noise shape: {continuation_noise.shape}")
        
        # Step 3: Combine
        x = torch.cat([prompt_embeddings, continuation_noise], dim=1)
        print(f"🔗 Combined shape: {x.shape}")
        
        # Step 4: Create mask
        mask = torch.zeros(1, total_length, dtype=torch.bool, device=model_device)
        mask[:, :prompt_length] = True
        print(f"🎭 Mask - preserve: {mask.sum().item()}, denoise: {(~mask).sum().item()}")
        
        # Initial output
        if 0 in show_steps:
            logits_0 = model.embedder.expected_embedding(x)
            from torch.distributions.categorical import Categorical
            distribution_0 = Categorical(logits=logits_0)
            sample_0 = distribution_0.sample()
            text_0 = tokenizer.decode(sample_0[0], skip_special_tokens=True)
            step_outputs[0] = text_0
            print(f"✅ Step 0 captured")
        
        # Diffusion loop
        print(f"\n🔄 Starting {num_steps} diffusion steps...")
        
        for i in range(num_steps):
            t = torch.full((1,), (num_steps - i) / num_steps, device=model_device)
            
            # Model prediction
            pred = model.model(x, t)
            
            # Update only continuation part
            if i < num_steps - 1:
                dt = 1.0 / num_steps
                x = torch.where(
                    mask.unsqueeze(-1).expand(-1, -1, model.embedder.embed_dim),
                    x,
                    x - dt * pred
                )
            
            # Capture intermediate outputs
            if i in show_steps and i > 0:
                logits_i = model.embedder.expected_embedding(x)
                from torch.distributions.categorical import Categorical
                distribution_i = Categorical(logits=logits_i)
                sample_i = distribution_i.sample()
                text_i = tokenizer.decode(sample_i[0], skip_special_tokens=True)
                step_outputs[i] = text_i
                print(f"✅ Step {i} captured")
        
        # Final output
        final_logits = model.embedder.expected_embedding(x)
        from torch.distributions.categorical import Categorical
        final_distribution = Categorical(logits=final_logits)
        final_sample = final_distribution.sample()
        
        full_story = tokenizer.decode(final_sample[0], skip_special_tokens=True)
        step_outputs[num_steps-1] = full_story
        
        print(f"\n🌊 STEP-BY-STEP EVOLUTION:")
        print("=" * 60)
        
        for step in sorted(step_outputs.keys()):
            if step == 0:
                print(f"🎲 Step {step} (Initial): {step_outputs[step]}")
            elif step == num_steps-1:
                print(f"✨ Step {step} (Final): {step_outputs[step]}")
            else:
                print(f"🔄 Step {step}: {step_outputs[step]}")
            print("-" * 40)
        
        print("=" * 60)
        print("✅ Test completed successfully!")

# Run the test
model.eval()
test_step_by_step(model, tokenizer)
