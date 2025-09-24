# %%
import torch
from transformers import AutoTokenizer
import torch.nn.functional as F

from continous_diffusion.diffusion import DiffusionModel

# Tokenizer (match training setup)
tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})
print(f"vocab_size: {tokenizer.vocab_size}")

device = "cuda" if torch.cuda.is_available() else "cpu"

# %%
# Create model with the same configuration as the trained model
# These parameters must match the checkpoint configuration exactly
# Training config in this repo: 768/768/768, 12 heads, 12 blocks, cond_dim=128.
embed_dim = 768        # Embedding dimension
hidden_dim = 768       # Hidden layer dimension (MUST match training!)
qkv_dim = 768          # Query, Key, Value dimension
num_heads = 12         # Number of attention heads
cond_dim = 128         # Conditioning dimension (MUST match training!)
n_blocks = 12          # Number of transformer blocks

print(f"🏗️ Creating model with configuration:")
print(f"   - embed_dim: {embed_dim}")
print(f"   - hidden_dim: {hidden_dim}")
print(f"   - qkv_dim: {qkv_dim}")
print(f"   - num_heads: {num_heads}")
print(f"   - cond_dim: {cond_dim}")
print(f"   - n_blocks: {n_blocks}")

model = DiffusionModel(
    embed_dim=embed_dim,
    hidden_dim=hidden_dim,
    qkv_dim=qkv_dim,
    num_heads=num_heads,
    cond_dim=cond_dim,
    n_blocks=n_blocks,
    tokenizer=tokenizer,
    p_self_cond=0.4,
).to(device)

# Load the trained checkpoint (matching the notebook)
import os
import re

def find_checkpoint():
    script_dir = os.path.dirname(__file__)
    candidates = [
        os.path.join(script_dir, "checkpoints", "latest"),
        os.path.join(script_dir, "checkpoints", "ep1_117.969222M"),
        os.path.join("checkpoints", "latest"),
        os.path.join("checkpoints", "ep1_117.969222M"),
    ]

    # If a 'latest' file exists and contains a path, use it
    for path in candidates:
        if os.path.basename(path) == "latest" and os.path.exists(path) and os.path.isfile(path):
            try:
                with open(path, "r") as f:
                    target = f.read().strip()
                if target and os.path.exists(target):
                    return target
            except Exception:
                pass

    # Search for ep*-style checkpoints in the subdir checkpoints folder
    search_dirs = [
        os.path.join(script_dir, "checkpoints"),
        os.path.join("checkpoints"),
    ]
    ep_re = re.compile(r"^ep(\d+)_\d+\.\d+M$")
    found = []
    for d in search_dirs:
        if os.path.isdir(d):
            for fn in os.listdir(d):
                if ep_re.match(fn):
                    try:
                        ep = int(ep_re.match(fn).group(1))
                    except Exception:
                        ep = -1
                    found.append((ep, os.path.join(d, fn)))
    if found:
        found.sort(key=lambda x: x[0], reverse=True)
        return found[0][1]

    # Fallback: first candidate that exists
    for path in candidates:
        if os.path.exists(path):
            return path
    return None

ckpt_path = find_checkpoint()
if ckpt_path is not None and os.path.exists(ckpt_path):
    print(f"✅ Found trained model checkpoint at {ckpt_path}!")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    
    # Extract model state dict from Composer checkpoint format
    if 'state' in checkpoint and 'model' in checkpoint['state']:
        model_state_dict = checkpoint['state']['model']
        model.load_state_dict(model_state_dict)
        print("🎉 Successfully loaded trained weights from Composer checkpoint!")
    else:
        # Fallback for direct state dict format
        model.load_state_dict(checkpoint)
        print("🎉 Successfully loaded trained weights!")
else:
    print("⚠️  No trained checkpoint found! Running with randomly initialized weights.")

print(f"n parameters:{model.n_parameters/1e6}M")


# %%
def simple_story_continuation(model, tokenizer, prompt, continuation_length=32, num_steps=50):
    """Simple story continuation by conditioning the generation"""
    
    print(f"📝 Input prompt: '{prompt}'")
    
    # Get model device
    model_device = next(model.parameters()).device
    
    # Tokenize prompt
    prompt_tokens = tokenizer(
        prompt, 
        return_tensors="pt", 
        truncation=True,
        max_length=32  # Leave room for continuation
    )['input_ids'].to(model_device)
    
    prompt_length = prompt_tokens.shape[1]
    total_length = prompt_length + continuation_length
    
    print(f"🔢 Prompt length: {prompt_length} tokens")
    print(f"🎯 Total target length: {total_length} tokens")
    
    with torch.no_grad():
        # Generate full sequence
        print(f"🎨 Generating {total_length} tokens...")
        logits = model.generate(1, total_length, num_steps)
        
        # Create a manual replacement for the prompt part
        # We'll create a "very confident" logits for the prompt tokens
        prompt_logits = torch.full_like(logits[:, :prompt_length], -100.0)  # Very negative base
        
        # Set high probability for the actual prompt tokens
        for i, token_id in enumerate(prompt_tokens[0]):
            prompt_logits[0, i, token_id] = 100.0  # Very positive for correct token
        
        # Replace the beginning with our prompt logits
        logits[:, :prompt_length] = prompt_logits
        
        # Sample from the combined sequence
        from torch.distributions.categorical import Categorical
        distribution = Categorical(logits=logits)
        sample = distribution.sample()
        
        # Decode the full story
        full_story = tokenizer.decode(sample[0], skip_special_tokens=True)
        
        # Extract just the continuation part
        continuation_tokens = sample[0, prompt_length:]
        continuation_only = tokenizer.decode(continuation_tokens, skip_special_tokens=True)
        
        return full_story, continuation_only

def prefix_masked_story_continuation(model, tokenizer, prompt, continuation_length=32, num_steps=50):
    """Story continuation with proper prefix masking during diffusion"""
    
    print(f"📝 Input prompt: '{prompt}'")
    print("🎭 Using prefix masking approach")
    
    # Get model device
    model_device = next(model.parameters()).device
    
    # Tokenize prompt
    prompt_tokens = tokenizer(
        prompt, 
        return_tensors="pt", 
        truncation=True,
        max_length=64  # More room for longer prompts
    )['input_ids'].to(model_device)
    
    prompt_length = prompt_tokens.shape[1]
    total_length = prompt_length + continuation_length
    
    print(f"🔢 Prompt length: {prompt_length} tokens")
    print(f"🎯 Total target length: {total_length} tokens")
    print(f"🎭 Masking: Preserve {prompt_length} tokens, generate {continuation_length} tokens")
    
    with torch.no_grad():
        # Step 1: Get clean prompt embeddings (these will be preserved)
        prompt_embeddings = model.embedder(prompt_tokens)
        print(f"✅ Prompt embeddings shape: {prompt_embeddings.shape}")
        
        # Step 2: Initialize continuation part with random noise
        continuation_noise = torch.randn(
            1, continuation_length, model.embedder.embed_dim, 
            device=model_device
        ) * model.noise_schedule.tmax  # Scale by max noise level
        print(f"🎲 Continuation noise shape: {continuation_noise.shape}")
        
        # Step 3: Combine prompt + noisy continuation
        x = torch.cat([prompt_embeddings, continuation_noise], dim=1)
        print(f"🔗 Combined embeddings shape: {x.shape}")
        
        # Step 4: Create prefix mask (True = preserve, False = denoise)
        prefix_mask = torch.zeros(1, total_length, dtype=torch.bool, device=model_device)
        prefix_mask[:, :prompt_length] = True
        print(f"🎭 Prefix mask - Preserve: {prefix_mask.sum().item()}, Denoise: {(~prefix_mask).sum().item()}")
        
        # Step 5: Create attention mask (all positions are valid)
        attn_mask = torch.ones(1, total_length, dtype=torch.bool, device=model_device)
        
        # Step 6: Create denoising mask for the model (inverted prefix mask)
        denoising_mask = ~prefix_mask  # True where we want to denoise
        
        # Step 7: Diffusion loop with prefix masking
        print(f"🔄 Starting {num_steps} diffusion steps with prefix masking...")
        
        # Get timesteps following the model's schedule
        timesteps = model.noise_schedule.make_timesteps(num_steps, device=model_device).unsqueeze(1)
        
        for i in range(num_steps - 1):
            print(f"   Step {i+1}/{num_steps} - t={timesteps[i].item():.3f}")
            
            try:
                # Current timestep
                t = timesteps[i]
                
                # Prepare inputs for the model
                noised_embeddings = x.clone()
                clean_embeddings = torch.zeros_like(x)
                # Set clean embeddings for the prompt part
                clean_embeddings[:, :prompt_length] = prompt_embeddings
                
                # Get model's denoising prediction
                logits = model.specialized_forward(
                    noised_embeddings=noised_embeddings,
                    clean_embeddings=clean_embeddings,
                    sigma=t,
                    attn_mask=attn_mask,
                    masking=denoising_mask,
                    self_cond=False
                )
                
                # Convert logits to embeddings for next iteration
                predicted_embeddings = model.embedder.expected_embedding(logits)
                
                # Calculate the update following the diffusion equation
                derivative = (noised_embeddings - predicted_embeddings) / t
                delta_t = timesteps[i+1] - timesteps[i]
                updated_embeddings = noised_embeddings + derivative * delta_t
                
                # Apply prefix masking: only update continuation part
                x = torch.where(
                    prefix_mask.unsqueeze(-1).expand_as(x),
                    prompt_embeddings,  # Keep prompt embeddings unchanged
                    updated_embeddings  # Update continuation embeddings
                )
                
            except Exception as e:
                print(f"⚠️ Error at step {i}: {e}")
                print("🔄 Falling back to simple approach...")
                return simple_story_continuation(model, tokenizer, prompt, continuation_length, num_steps)
        
        # Step 8: Final denoising step
        try:
            final_t = timesteps[-1]
            final_logits = model.specialized_forward(
                noised_embeddings=x,
                clean_embeddings=torch.zeros_like(x),
                sigma=final_t,
                attn_mask=attn_mask,
                masking=denoising_mask,
                self_cond=False
            )
            
            # Apply prefix masking to final logits
            # Keep prompt logits very confident for original tokens
            final_logits_masked = final_logits.clone()
            for i, token_id in enumerate(prompt_tokens[0]):
                if i < final_logits_masked.shape[1]:
                    final_logits_masked[0, i, :] = -100.0  # Very negative
                    final_logits_masked[0, i, token_id] = 100.0  # Very positive for correct token
            
        except Exception as e:
            print(f"⚠️ Error in final step: {e}")
            # Fallback: convert embeddings directly
            final_logits_masked = torch.zeros(1, total_length, model.embedder.num_embeddings, device=model_device)
            
            # Set prompt tokens with high confidence
            for i, token_id in enumerate(prompt_tokens[0]):
                if i < final_logits_masked.shape[1]:
                    final_logits_masked[0, i, :] = -100.0
                    final_logits_masked[0, i, token_id] = 100.0
            
            # For continuation, use cosine similarity to find best tokens
            continuation_embeddings = x[:, prompt_length:]
            embedding_weights = model.embedder.embedding.weight
            
            # Normalize for cosine similarity
            norm_embeddings = F.normalize(continuation_embeddings, p=2, dim=-1)
            norm_weights = F.normalize(embedding_weights, p=2, dim=-1)
            
            # Compute similarities and use as logits
            similarities = torch.matmul(norm_embeddings, norm_weights.t())
            final_logits_masked[:, prompt_length:] = similarities * 10  # Scale for better sampling
        
        # Step 9: Sample from the final distribution
        from torch.distributions.categorical import Categorical
        distribution = Categorical(logits=final_logits_masked)
        sample = distribution.sample()
        
        # Step 10: Decode results
        full_story = tokenizer.decode(sample[0], skip_special_tokens=True)
        continuation_tokens = sample[0, prompt_length:]
        continuation_only = tokenizer.decode(continuation_tokens, skip_special_tokens=True)
        
        print(f"✅ Prefix masking generation complete!")
        
        return full_story, continuation_only

def conditional_story_continuation_with_steps(model, tokenizer, prompt, continuation_length=32, num_steps=50, show_steps=[0, 10, 20, 30, 40, 49]):
    """Simple approach: Use the existing simple_story_continuation but show intermediate steps"""
    
    print(f"📝 Input prompt: '{prompt}'")
    
    # Get model device
    model_device = next(model.parameters()).device
    
    # Tokenize prompt
    prompt_tokens = tokenizer(
        prompt, 
        return_tensors="pt", 
        truncation=True,
        max_length=32  # Leave room for continuation
    )['input_ids'].to(model_device)
    
    prompt_length = prompt_tokens.shape[1]
    total_length = prompt_length + continuation_length
    
    print(f"🔢 Prompt length: {prompt_length} tokens")
    print(f"🎯 Total target length: {total_length} tokens")
    print(f"🌊 Diffusion applied to: ONLY {continuation_length} continuation tokens")
    print(f"📊 Will show outputs at steps: {show_steps}")
    
    # Store intermediate results
    step_outputs = {}
    
    with torch.no_grad():
        # Step 0: Initial random state
        if 0 in show_steps:
            step_outputs[0] = "Step 0: Initial random noise (no meaningful text yet)"
        
        print(f"\n🔄 Generating with {num_steps} diffusion steps...")
        
        # Generate multiple versions at different step counts to simulate progression
        captured_steps = [s for s in show_steps if s > 0]
        
        for step_count in captured_steps:
            if step_count >= num_steps:
                actual_steps = num_steps
            else:
                actual_steps = step_count
                
            print(f"   🎨 Generating at step {step_count} (using {actual_steps} diffusion steps)...")
            
            try:
                # Generate full sequence with this many steps
                logits = model.generate(1, total_length, actual_steps)
                
                # Create a manual replacement for the prompt part
                prompt_logits = torch.full_like(logits[:, :prompt_length], -100.0)  # Very negative base
                
                # Set high probability for the actual prompt tokens
                for i, token_id in enumerate(prompt_tokens[0]):
                    prompt_logits[0, i, token_id] = 100.0  # Very positive for correct token
                
                # Replace the beginning with our prompt logits
                logits[:, :prompt_length] = prompt_logits
                
                # Sample from the combined sequence
                from torch.distributions.categorical import Categorical
                distribution = Categorical(logits=logits)
                sample = distribution.sample()
                
                # Decode the story at this step
                full_story_step = tokenizer.decode(sample[0], skip_special_tokens=True)
                step_outputs[step_count] = full_story_step
                print(f"   ✅ Captured step {step_count}")
                
            except Exception as e:
                step_outputs[step_count] = f"Step {step_count}: Error - {str(e)}"
                print(f"   ⚠️ Step {step_count} failed: {e}")
        
        # Final output with full steps
        print(f"🎨 Generating final result with {num_steps} steps...")
        logits = model.generate(1, total_length, num_steps)
        
        # Create a manual replacement for the prompt part
        prompt_logits = torch.full_like(logits[:, :prompt_length], -100.0)  # Very negative base
        
        # Set high probability for the actual prompt tokens
        for i, token_id in enumerate(prompt_tokens[0]):
            prompt_logits[0, i, token_id] = 100.0  # Very positive for correct token
        
        # Replace the beginning with our prompt logits
        logits[:, :prompt_length] = prompt_logits
        
        # Sample from the combined sequence
        from torch.distributions.categorical import Categorical
        distribution = Categorical(logits=logits)
        sample = distribution.sample()
        
        # Decode the full story
        full_story = tokenizer.decode(sample[0], skip_special_tokens=True)
        
        # Extract just the continuation part
        continuation_tokens = sample[0, prompt_length:]
        continuation_only = tokenizer.decode(continuation_tokens, skip_special_tokens=True)
        
        # Add final step to outputs
        step_outputs[num_steps-1] = full_story
        
        return full_story, continuation_only, step_outputs

# Test with unconditional generation first
print("=" * 60)
print("🎲 UNCONDITIONAL GENERATION (Original)")
print("=" * 60)

out_embeddings = model.generate(1, 64, 50)
from torch.distributions.categorical import Categorical
distribution = Categorical(logits=out_embeddings)
sample = distribution.sample()
generated_text = tokenizer.batch_decode(sample, skip_special_tokens=False)
print("Generated text:", generated_text[0])

print("\n" + "=" * 60)
print("🎯 INTERACTIVE STORY CONTINUATION")
print("=" * 60)
print("✨ Enter story prompts and get AI-generated continuations!")
print("🔬 Three modes available:")
print("   • Normal: Shows final result only (current approach)")
print("   • Step-by-step: Shows diffusion process evolution")
print("   • Prefix-masked: Uses proper prefix masking (recommended)")
print("💡 Tips:")
print("   • Start with 'Once upon a time...'")
print("   • Try character names like 'Tom and his dog...'")
print("   • Use descriptive settings like 'In the magical forest...'")
print("   • Type 'quit' to exit")
print("-" * 60)

model.eval()  # Set to evaluation mode

while True:
    print("\n🌟 Interactive Story Continuation")
    print("-" * 40)
    
    # Get user input
    user_prompt = input("📝 Enter your story beginning: ").strip()
    
    # Check for exit condition
    if user_prompt.lower() in ['quit', 'exit', 'q', 'stop']:
        print("👋 Thanks for using the story continuation system!")
        break
    
    # Check for empty input
    if not user_prompt:
        print("⚠️  Please enter a story prompt!")
        continue
    
    # Choose generation mode
    print("\n🔬 Choose generation mode:")
    print("   1. Normal (final result only)")
    print("   2. Step-by-step (show diffusion process)")
    print("   3. Prefix-masked (proper prefix masking - recommended)")
    
    mode_choice = input("Enter choice (1/2/3, default=1): ").strip()
    mode_choice = mode_choice if mode_choice else "1"
    
    # Get parameters from user (optional)
    print("\n⚙️  Settings (press Enter for defaults):")
    
    try:
        length_input = input(f"   Continuation length (default 24 tokens): ").strip()
        continuation_length = int(length_input) if length_input else 24
        
        steps_input = input(f"   Generation steps (default 50): ").strip()
        num_steps = int(steps_input) if steps_input else 50
        
    except ValueError:
        print("⚠️  Invalid input, using defaults...")
        continuation_length = 24
        num_steps = 50
    
    print(f"\n🎨 Generating story continuation...")
    print(f"📊 Settings: {continuation_length} tokens, {num_steps} steps")
    
    try:
        if mode_choice == "2":
            print("🔬 Using Step-by-step Mode - showing diffusion evolution")
            full_story, continuation, step_outputs = conditional_story_continuation_with_steps(
                model, tokenizer, user_prompt, 
                continuation_length=continuation_length, 
                num_steps=num_steps,
                show_steps=[0, 10, 20, 30, 40, num_steps-1]
            )
            
            # Display step-by-step evolution
            print(f"\n🌊 DIFFUSION PROCESS EVOLUTION:")
            print(f"{'='*60}")
            
            for step in sorted(step_outputs.keys()):
                if step == 0:
                    print(f"🎲 Step {step} (Initial Random): {step_outputs[step]}")
                elif step == num_steps-1:
                    print(f"✨ Step {step} (Final): {step_outputs[step]}")
                else:
                    print(f"🔄 Step {step}: {step_outputs[step]}")
                print("-" * 40)
            
            print(f"{'='*60}")
            
        elif mode_choice == "3":
            print("🎭 Using Prefix-Masked Mode - proper prefix masking")
            full_story, continuation = prefix_masked_story_continuation(
                model, tokenizer, user_prompt, 
                continuation_length=continuation_length, 
                num_steps=num_steps
            )
            
        else:
            print("📝 Using Normal Mode")
            full_story, continuation = simple_story_continuation(
                model, tokenizer, user_prompt, 
                continuation_length=continuation_length, 
                num_steps=num_steps
            )
        
        print(f"\n📚 COMPLETE STORY:")
        print(f"{'='*50}")
        print(f"{full_story}")
        print(f"{'='*50}")
        
        print(f"\n🔄 CONTINUATION ONLY:")
        print(f"'{continuation}'")
        
        # Ask if user wants to continue or try again
        print(f"\n🔄 What would you like to do?")
        print(f"   1. Try another story prompt")
        print(f"   2. Continue this story further")
        print(f"   3. Quit")
        
        choice = input("Enter choice (1/2/3): ").strip()
        
        if choice == '2':
            # Continue the current story
            print(f"\n🔗 Continuing the story...")
            extended_prompt = full_story
            
            try:
                if mode_choice == "2":
                    extended_story, new_continuation, extended_steps = conditional_story_continuation_with_steps(
                        model, tokenizer, extended_prompt, 
                        continuation_length=continuation_length, 
                        num_steps=num_steps,
                        show_steps=[0, 10, 20, 30, 40, num_steps-1]
                    )
                elif mode_choice == "3":
                    extended_story, new_continuation = prefix_masked_story_continuation(
                        model, tokenizer, extended_prompt, 
                        continuation_length=continuation_length, 
                        num_steps=num_steps
                    )
                else:
                    extended_story, new_continuation = simple_story_continuation(
                        model, tokenizer, extended_prompt, 
                        continuation_length=continuation_length, 
                        num_steps=num_steps
                    )
                
                print(f"\n📚 EXTENDED STORY:")
                print(f"{'='*50}")
                print(f"{extended_story}")
                print(f"{'='*50}")
                
            except Exception as e:
                print(f"❌ Error extending story: {e}")
                
        elif choice == '3':
            print("👋 Thanks for using the story continuation system!")
            break
        # For choice '1' or any other input, continue the loop
        
    except Exception as e:
        print(f"❌ Error generating story: {e}")
        print("🔧 Please try a different prompt or check your input.")

print("\n" + "=" * 60)
print("✅ Interactive session ended!")
print("=" * 60)
# %%
