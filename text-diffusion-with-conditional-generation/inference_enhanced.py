#!/usr/bin/env python3
"""
Enhanced Inference script for instruction-tuned text diffusion model with LoRA.
Supports special tokens and proper instruction formatting.
"""

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from continous_diffusion.diffusion import DiffusionModel
from continous_diffusion.lora import apply_lora_to_model
import argparse
import json
import os


def setup_enhanced_tokenizer():
    """
    Setup tokenizer with instruction-specific special tokens.
    """
    tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    
    # Add instruction-specific special tokens
    special_tokens = {
        'pad_token': '[PAD]',
        'additional_special_tokens': [
            '[INST]',      # Instruction start
            '[/INST]',     # Instruction end  
            '[RESP]',      # Response start
            '[/RESP]',     # Response end
            '[INPUT]',     # Input context (when available)
            '[/INPUT]'     # Input context end
        ]
    }
    
    tokenizer.add_special_tokens(special_tokens)
    return tokenizer


def load_enhanced_model(base_checkpoint_path: str, lora_checkpoint_path: str):
    """
    Load the base model and apply LoRA weights with enhanced configuration.
    """
    print("Setting up enhanced tokenizer...")
    tokenizer = setup_enhanced_tokenizer()
    
    print("Loading model configuration...")
    # Load LoRA checkpoint to get configuration
    lora_checkpoint = torch.load(lora_checkpoint_path, map_location="cpu")
    lora_config = lora_checkpoint.get('lora_config', {})
    model_config = lora_checkpoint.get('model_config', {})
    
    # Create model with same architecture
    embed_dim = model_config.get('embed_dim', 512)
    hidden_dim = model_config.get('hidden_dim', 2048)
    qkv_dim = model_config.get('qkv_dim', 512)
    num_heads = model_config.get('num_heads', 8)
    cond_dim = model_config.get('cond_dim', 128)
    n_blocks = model_config.get('n_blocks', 10)
    
    print(f"Model architecture: {embed_dim=}, {hidden_dim=}, {qkv_dim=}, {num_heads=}, {cond_dim=}, {n_blocks=}")
    
    model = DiffusionModel(embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks, tokenizer, p_self_cond=0.5)
    
    # Resize embeddings for new tokens
    model.transformer.embedding_to_hidden = torch.nn.Linear(4*embed_dim, hidden_dim)
    model.transformer.hidden_to_logits = torch.nn.Linear(hidden_dim, tokenizer.vocab_size)
    
    print("Loading base checkpoint...")
    base_checkpoint = torch.load(base_checkpoint_path, map_location="cpu")
    if 'state' in base_checkpoint:
        model.load_state_dict(base_checkpoint['state']['model'], strict=False)
    else:
        model.load_state_dict(base_checkpoint, strict=False)
    
    print("Applying LoRA configuration...")
    # Apply LoRA to the model (this creates the LoRA layers)
    for component_name, config in lora_config.items():
        model = apply_lora_to_model(
            model,
            target_modules=config["target_modules"],
            rank=config["rank"],
            alpha=config["alpha"],
            dropout=config["dropout"]
        )
    
    print("Loading LoRA weights...")
    # Load the LoRA-adapted state dict
    model.load_state_dict(lora_checkpoint['state']['model'], strict=False)
    
    model.eval()
    return model, tokenizer


def format_instruction(instruction: str, input_text: str = "") -> str:
    """
    Format instruction with special tokens for inference.
    """
    input_text = input_text.strip()
    
    if input_text:
        prompt = f"[INST]{instruction}[/INST][INPUT]{input_text}[/INPUT][RESP]"
    else:
        prompt = f"[INST]{instruction}[/INST][RESP]"
    
    return prompt


def generate_response(model, tokenizer, prompt: str, max_length: int = 512, temperature: float = 0.8, top_p: float = 0.9, device: str = "cuda") -> str:
    """
    Generate response using the instruction-tuned model.
    """
    # Tokenize the prompt
    inputs = tokenizer(
        prompt, 
        return_tensors="pt", 
        padding=True, 
        truncation=True, 
        max_length=max_length//2  # Leave room for response
    ).to(device)
    
    model = model.to(device)
    
    with torch.no_grad():
        # For diffusion models, we need to use the sampling process
        # This is a simplified version - you may need to adapt based on your specific diffusion implementation
        
        # Get input embeddings
        input_ids = inputs['input_ids']
        attention_mask = inputs.get('attention_mask')
        
        # Start with the prompt tokens
        generated = input_ids.clone()
        
        # Look for [RESP] token to know where to start generating
        resp_token_id = tokenizer.convert_tokens_to_ids('[RESP]')
        end_resp_token_id = tokenizer.convert_tokens_to_ids('[/RESP]')
        
        # Generate tokens one by one (simplified autoregressive generation)
        for _ in range(max_length - input_ids.shape[1]):
            # Create attention mask for current sequence
            current_attention_mask = torch.ones_like(generated)
            
            # Get model outputs (this would need to be adapted for your specific diffusion model)
            # For now, using a placeholder - you'll need to implement proper diffusion sampling
            try:
                # This is a simplified approach - adapt based on your model's forward method
                outputs = model.transformer.hidden_to_logits(
                    model.transformer.embedding_to_hidden(
                        model.embedding(generated)
                    )
                )
                
                # Get logits for next token
                next_token_logits = outputs[:, -1, :] / temperature
                
                # Apply top-p sampling
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    next_token_logits[indices_to_remove] = float('-inf')
                
                # Sample next token
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                # Check if we hit the end token
                if next_token.item() == end_resp_token_id:
                    break
                    
                # Append to generated sequence
                generated = torch.cat([generated, next_token], dim=-1)
                
            except Exception as e:
                print(f"Generation error: {e}")
                break
    
    # Decode the generated text
    generated_text = tokenizer.decode(generated[0], skip_special_tokens=False)
    
    # Extract just the response part
    if '[RESP]' in generated_text:
        response_start = generated_text.find('[RESP]') + len('[RESP]')
        if '[/RESP]' in generated_text:
            response_end = generated_text.find('[/RESP]')
            response = generated_text[response_start:response_end].strip()
        else:
            response = generated_text[response_start:].strip()
    else:
        response = generated_text
    
    return response


def interactive_mode(model, tokenizer, device: str = "cuda"):
    """
    Interactive mode for testing the instruction-tuned model.
    """
    print("\n" + "="*60)
    print("🤖 Enhanced Instruction-Tuned Text Diffusion Model")
    print("="*60)
    print("Enter 'quit' to exit")
    print("Enter 'help' for examples")
    print("-"*60)
    
    while True:
        try:
            instruction = input("\n📝 Instruction: ").strip()
            
            if instruction.lower() in ['quit', 'exit', 'q']:
                print("Goodbye! 👋")
                break
                
            if instruction.lower() == 'help':
                print("\n💡 Example instructions:")
                print("- Explain machine learning in simple terms")
                print("- Write a short story about a robot")
                print("- Summarize the benefits of exercise")
                print("- Create a recipe for chocolate chip cookies")
                print("- List 5 tips for better sleep")
                continue
            
            if not instruction:
                print("⚠️ Please enter an instruction")
                continue
            
            input_text = input("📄 Input (optional): ").strip()
            
            # Format the prompt
            prompt = format_instruction(instruction, input_text)
            print(f"\n🔄 Generating response...")
            print(f"📋 Formatted prompt: {prompt[:100]}...")
            
            # Generate response
            response = generate_response(
                model, tokenizer, prompt, 
                max_length=512, 
                temperature=0.8, 
                top_p=0.9, 
                device=device
            )
            
            print(f"\n🤖 Response:")
            print("-" * 40)
            print(response)
            print("-" * 40)
            
        except KeyboardInterrupt:
            print("\nGoodbye! 👋")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


def main():
    parser = argparse.ArgumentParser(description="Enhanced inference for instruction-tuned text diffusion model")
    parser.add_argument("--base_checkpoint", type=str, required=True, help="Path to base pretrained checkpoint")
    parser.add_argument("--lora_checkpoint", type=str, required=True, help="Path to LoRA checkpoint")
    parser.add_argument("--instruction", type=str, help="Single instruction to process")
    parser.add_argument("--input", type=str, default="", help="Optional input context")
    parser.add_argument("--interactive", action="store_true", help="Run in interactive mode")
    parser.add_argument("--max_length", type=int, default=512, help="Maximum generation length")
    parser.add_argument("--temperature", type=float, default=0.8, help="Generation temperature")
    parser.add_argument("--top_p", type=float, default=0.9, help="Top-p sampling threshold")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    
    args = parser.parse_args()
    
    print("🚀 Loading enhanced instruction-tuned model...")
    
    # Load model and tokenizer
    model, tokenizer = load_enhanced_model(args.base_checkpoint, args.lora_checkpoint)
    
    print(f"✅ Model loaded successfully!")
    print(f"📊 Vocabulary size: {tokenizer.vocab_size}")
    print(f"🔧 Model parameters: {model.n_parameters/1e6:.2f}M")
    
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"💻 Using device: {device}")
    
    if args.interactive:
        interactive_mode(model, tokenizer, device)
    elif args.instruction:
        # Single instruction mode
        prompt = format_instruction(args.instruction, args.input)
        print(f"\n📋 Formatted prompt: {prompt}")
        print("🔄 Generating response...")
        
        response = generate_response(
            model, tokenizer, prompt,
            max_length=args.max_length,
            temperature=args.temperature,
            top_p=args.top_p,
            device=device
        )
        
        print(f"\n📝 Instruction: {args.instruction}")
        if args.input:
            print(f"📄 Input: {args.input}")
        print(f"🤖 Response:")
        print("-" * 40)
        print(response)
        print("-" * 40)
    else:
        print("❌ Please provide either --instruction or --interactive flag")
        return


if __name__ == "__main__":
    main()