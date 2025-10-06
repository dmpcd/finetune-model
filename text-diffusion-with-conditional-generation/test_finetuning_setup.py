#!/usr/bin/env python3
"""
Quick test script to validate the instruction fine-tuning setup before running full training.
"""

import os
import torch
from transformers import AutoTokenizer
from datasets import load_dataset

def test_checkpoint_loading(checkpoint_path):
    """Test if checkpoint can be loaded."""
    print(f"🧪 Testing checkpoint loading: {checkpoint_path}")
    
    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return False
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if 'state' in checkpoint:
            print(f"✅ Checkpoint format: Composer (has 'state' key)")
            model_state = checkpoint['state']['model']
        else:
            print(f"✅ Checkpoint format: PyTorch (direct state_dict)")
            model_state = checkpoint
        
        print(f"✅ Model state dict keys: {len(model_state.keys())} parameters")
        return True
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        return False

def test_tokenizer_setup():
    """Test the enhanced tokenizer setup."""
    print(f"\n🧪 Testing enhanced tokenizer setup...")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
        
        # Add special tokens
        special_tokens = {
            'pad_token': '[PAD]',
            'additional_special_tokens': [
                '[INST]', '[/INST]', '[INPUT]', '[/INPUT]', 
                '[RESP]', '[/RESP]', '[SEP]', '[START]', '[END]'
            ]
        }
        
        num_added = tokenizer.add_special_tokens(special_tokens)
        print(f"✅ Added {num_added} special tokens")
        print(f"✅ New vocab size: {tokenizer.vocab_size}")
        
        # Test tokenization
        test_text = "[START][INST]Test instruction[/INST][SEP][RESP]Test response[/RESP][END]"
        tokens = tokenizer.tokenize(test_text)
        special_found = [t for t in tokens if t.startswith('[') and t.endswith(']')]
        print(f"✅ Special tokens found in test: {special_found}")
        
        return True
    except Exception as e:
        print(f"❌ Error with tokenizer: {e}")
        return False

def test_dataset_loading(dataset_name="tatsu-lab/alpaca", max_samples=10):
    """Test dataset loading and formatting."""
    print(f"\n🧪 Testing dataset loading: {dataset_name}")
    
    try:
        dataset = load_dataset(dataset_name)['train']
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))
        
        print(f"✅ Loaded {len(dataset)} examples")
        
        # Test formatting
        example = dataset[0]
        print(f"✅ Sample example keys: {list(example.keys())}")
        print(f"✅ Instruction: {example['instruction'][:50]}...")
        print(f"✅ Output: {example['output'][:50]}...")
        
        # Test enhanced formatting
        instruction = example['instruction'].strip()
        inp = example.get('input', '').strip()
        output = example['output'].strip()
        
        if inp:
            formatted = f"[START][INST]{instruction}[/INST][INPUT]{inp}[/INPUT][SEP][RESP]{output}[/RESP][END]"
        else:
            formatted = f"[START][INST]{instruction}[/INST][SEP][RESP]{output}[/RESP][END]"
        
        print(f"✅ Formatted example: {formatted[:100]}...")
        return True
    except Exception as e:
        print(f"❌ Error with dataset: {e}")
        return False

def test_gpu_setup():
    """Test GPU availability."""
    print(f"\n🧪 Testing GPU setup...")
    
    if torch.cuda.is_available():
        print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
        print(f"✅ CUDA version: {torch.version.cuda}")
        print(f"✅ GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
        return True
    else:
        print(f"⚠️ CUDA not available - will use CPU (very slow)")
        return False

def run_all_tests(checkpoint_path):
    """Run all validation tests."""
    print("🧪 RUNNING PRE-TRAINING VALIDATION TESTS")
    print("=" * 60)
    
    tests = [
        ("Checkpoint Loading", lambda: test_checkpoint_loading(checkpoint_path)),
        ("Tokenizer Setup", test_tokenizer_setup),
        ("Dataset Loading", test_dataset_loading),
        ("GPU Setup", test_gpu_setup),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} failed with error: {e}")
            results.append((test_name, False))
    
    print("\n" + "=" * 60)
    print("🏁 TEST RESULTS SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name}: {status}")
        if not result:
            all_passed = False
    
    print("=" * 60)
    if all_passed:
        print("🎉 All tests passed! Ready to start fine-tuning!")
        print("\n🚀 Run fine-tuning with:")
        print(f"python instruction_finetue_with_tokens.py --checkpoint {checkpoint_path} --dataset tatsu-lab/alpaca --batch_size 16 --max_samples 5000")
    else:
        print("⚠️ Some tests failed. Please fix issues before training.")
    
    return all_passed

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test instruction fine-tuning setup")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to pretrained checkpoint")
    
    args = parser.parse_args()
    
    success = run_all_tests(args.checkpoint)
    exit(0 if success else 1)