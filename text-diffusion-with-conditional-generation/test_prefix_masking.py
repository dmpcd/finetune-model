# %%
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer
import torch.nn.functional as F

from continous_diffusion import DiffusionModel

# Load the TinyStories dataset
dataset = load_dataset("roneneldan/TinyStories")

tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")  # or any suitable tokenizer
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})
vocab_size=tokenizer.vocab_size+1
print(f"vocab_size: {tokenizer.vocab_size}")
# Preprocess the dataset
def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

tokenized_datasets = dataset.map(tokenize_function, batched=True)
tokenized_datasets.set_format("torch")  

device="cuda" if torch.cuda.is_available() else "cpu"

# %%
# Create model with the same configuration as the notebook
embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks = 64, 1024, 1024, 8, 128, 8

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

# Load the trained checkpoint
import os
if os.path.exists("checkpoints/ep1_138.617922M"):
    print("✅ Found trained model checkpoint!")
    checkpoint = torch.load("checkpoints/ep1_138.617922M", map_location=device, weights_only=False)
    print("🎉 Successfully loaded checkpoint file")
    
    # Extract model state dict from Composer checkpoint format
    if 'state' in checkpoint and 'model' in checkpoint['state']:
        model_state_dict = checkpoint['state']['model']
        model.load_state_dict(model_state_dict)
        print("🎉 Successfully loaded 138M trained weights from Composer checkpoint!")
    else:
        # Fallback for direct state dict format
        model.load_state_dict(checkpoint)
        print("🎉 Successfully loaded 138M trained weights!")
        
    print(f"n parameters: {model.n_parameters/1e6:.2f}M")
    
else:
    print("⚠️  No trained checkpoint found!")

print(f"n parameters:{model.n_parameters/1e6}M")


print("🚀 Ready to test prefix masking! Use mode 3 in the interactive interface.")
print("Expected improvements:")
print("  ✅ Better prompt preservation during diffusion")
print("  ✅ More coherent story continuations")
print("  ✅ No computational waste on prompt area")
print("  ✅ Better context understanding")
print("-" * 60)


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
    
    print(f"🔢 Prompt length: {prompt_length} tokens")
    print(f"🎯 Continuation length: {continuation_length} tokens")
    print(f"🎭 Masking: Preserve {prompt_length} tokens, denoise {continuation_length} tokens")
    
    with torch.no_grad():
        # Use the new true prefix masking method
        print(f"🎨 Generating with prefix-aware approach...")
        
        logits = model.prefix_masked_generate(
            prompt_tokens, 
            continuation_length, 
            num_steps
        )
        
        # Sample from the final distribution
        from torch.distributions.categorical import Categorical
        distribution = Categorical(logits=logits)
        sample = distribution.sample()
        
        # Decode results
        full_story = tokenizer.decode(sample[0], skip_special_tokens=True)
        continuation_tokens = sample[0, prompt_length:]
        continuation_only = tokenizer.decode(continuation_tokens, skip_special_tokens=True)
        
        print(f"✅ Prefix masking generation complete!")
        
        return full_story, continuation_only


# %%
def compare_methods():
    """Compare different generation methods"""
    
    test_prompts = [
        "Once upon a time, there was a cat called Garfield.",
        "In a magical forest, a young wizard discovered",
        "The last dragon on Earth decided to"
    ]
    
    print("🔍 COMPARING GENERATION METHODS")
    print("=" * 60)
    
    model.eval()
    
    for prompt in test_prompts:
        print(f"\n🎯 Testing: '{prompt}'")
        print("-" * 50)
        
        # Test original method
        print("📝 Method 1: Original (post-generation replacement)")
        story1, cont1 = simple_story_continuation(model, tokenizer, prompt, 24, 30)
        print(f"Result: {story1}")
        
        print("\n🎭 Method 2: Prefix-masked (stronger prompt preservation)")
        story2, cont2 = prefix_masked_story_continuation(model, tokenizer, prompt, 24, 30)
        print(f"Result: {story2}")
        
        print("=" * 60)

# Run comparison
print("\n🧪 Testing both methods:")
compare_methods()


# %%
# Interactive interface
print("\n" + "=" * 60)
print("🎯 INTERACTIVE STORY CONTINUATION")
print("=" * 60)
print("✨ Enter story prompts and get AI-generated continuations!")
print("🔬 Two modes available:")
print("   • Normal: Original method")
print("   • Prefix-masked: Improved method (recommended)")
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
    print("   1. Normal (original method)")
    print("   2. Prefix-masked continuation (recommended)")
    
    mode_choice = input("Enter choice (1/2, default=2): ").strip()
    mode_choice = mode_choice if mode_choice else "2"
    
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
            print("🎭 Using Prefix-Masked Mode")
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
