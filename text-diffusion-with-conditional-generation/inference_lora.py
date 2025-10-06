#!/usr/bin/env python3
"""
Inference script for instruction-tuned text diffusion model with LoRA.
"""

import torch
from transformers import AutoTokenizer
from continous_diffusion.diffusion import DiffusionModel
from continous_diffusion.lora import apply_lora_to_model, DIFFUSION_LORA_CONFIG
import argparse
import json


def load_lora_model(base_checkpoint_path: str, lora_checkpoint_path: str, device: str = "cuda"):
    """
    Load a model with LoRA weights applied.
    """
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    
    # Create base model
    embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks = 512, 2048, 512, 8, 128, 10
    model = DiffusionModel(embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks, tokenizer, p_self_cond=0.5)
    
    # Load base weights
    base_checkpoint = torch.load(base_checkpoint_path, map_location="cpu")
    model.load_state_dict(base_checkpoint['state']['model'])
    print(f"✅ Loaded base model from: {base_checkpoint_path}")
    
    # Load LoRA checkpoint
    lora_checkpoint = torch.load(lora_checkpoint_path, map_location="cpu")
    
    # Apply LoRA structure
    if 'lora_config' in lora_checkpoint:
        lora_config = lora_checkpoint['lora_config']
    else:
        lora_config = DIFFUSION_LORA_CONFIG
    
    # Apply LoRA to model
    for component_name, config in lora_config.items():
        model = apply_lora_to_model(
            model,
            target_modules=config["target_modules"],
            rank=config["rank"],
            alpha=config["alpha"],
            dropout=config["dropout"]
        )
    
    # Load LoRA weights
    model.load_state_dict(lora_checkpoint['state']['model'], strict=False)
    print(f"✅ Loaded LoRA weights from: {lora_checkpoint_path}")
    
    model.to(device)
    model.eval()
    
    return model, tokenizer


def generate_response(
    model, 
    tokenizer, 
    instruction: str, 
    input_text: str = "",
    max_length: int = 512,
    num_steps: int = 50,
    temperature: float = 1.0,
    device: str = "cuda"
):
    """
    Generate a response to an instruction using the diffusion model.
    """
    # Format the prompt
    if input_text:
        prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
    else:
        prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
    
    # Tokenize
    tokens = tokenizer(prompt, return_tensors="pt", max_length=max_length, padding="max_length", truncation=True)
    input_ids = tokens["input_ids"].to(device)
    
    # Generate using the diffusion model
    with torch.no_grad():
        # This is a simplified generation - you may need to implement proper diffusion sampling
        generated = model.generate(
            input_ids, 
            max_length=max_length,
            num_steps=num_steps,
            temperature=temperature
        )
    
    # Decode the response
    response = tokenizer.decode(generated[0], skip_special_tokens=True)
    
    # Extract only the response part
    if "### Response:\n" in response:
        response = response.split("### Response:\n")[-1].strip()
    
    return response


def interactive_mode(model, tokenizer, device):
    """
    Interactive chat mode.
    """
    print("\n" + "="*50)
    print("Interactive Instruction Mode")
    print("Type 'quit' to exit, 'clear' to clear history")
    print("="*50 + "\n")
    
    while True:
        try:
            instruction = input("Instruction: ").strip()
            
            if instruction.lower() in ['quit', 'exit', 'q']:
                break
            elif instruction.lower() == 'clear':
                print("Chat cleared.")
                continue
            elif not instruction:
                continue
            
            input_text = input("Input (optional): ").strip()
            
            print("\nGenerating response...")
            response = generate_response(
                model, tokenizer, instruction, input_text, device=device
            )
            
            print(f"\nResponse: {response}\n")
            print("-" * 50)
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")


def main():
    parser = argparse.ArgumentParser(description="Inference with LoRA instruction-tuned model")
    parser.add_argument("--base_checkpoint", type=str, required=True, help="Path to base pretrained checkpoint")
    parser.add_argument("--lora_checkpoint", type=str, required=True, help="Path to LoRA checkpoint")
    parser.add_argument("--instruction", type=str, help="Single instruction to process")
    parser.add_argument("--input", type=str, default="", help="Input text for the instruction")
    parser.add_argument("--interactive", action="store_true", help="Run in interactive mode")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    parser.add_argument("--max_length", type=int, default=512, help="Maximum sequence length")
    parser.add_argument("--num_steps", type=int, default=50, help="Number of diffusion steps")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    
    args = parser.parse_args()
    
    print("Loading LoRA model...")
    model, tokenizer = load_lora_model(
        args.base_checkpoint, 
        args.lora_checkpoint, 
        device=args.device
    )
    print("Model loaded successfully!")
    
    if args.interactive:
        interactive_mode(model, tokenizer, args.device)
    elif args.instruction:
        print(f"\nInstruction: {args.instruction}")
        if args.input:
            print(f"Input: {args.input}")
        
        response = generate_response(
            model, tokenizer, 
            args.instruction, 
            args.input,
            max_length=args.max_length,
            num_steps=args.num_steps,
            temperature=args.temperature,
            device=args.device
        )
        
        print(f"\nResponse: {response}")
    else:
        print("Please provide --instruction or use --interactive mode")


if __name__ == "__main__":
    main()