#!/usr/bin/env python3
"""
Test script to demonstrate the enhanced special token implementation.
Shows how the dialog-summary style preprocessing works with special tokens.
"""

from transformers import AutoTokenizer

def setup_enhanced_tokenizer():
    """Setup tokenizer with special tokens for instruction-response separation."""
    tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    
    special_tokens = {
        'pad_token': '[PAD]',
        'additional_special_tokens': [
            '[INST]', '[/INST]',   # Instruction boundaries
            '[INPUT]', '[/INPUT]', # Input context boundaries  
            '[RESP]', '[/RESP]',   # Response boundaries
            '[SEP]',               # Separator
            '[START]', '[END]'     # Sequence boundaries
        ]
    }
    
    num_added = tokenizer.add_special_tokens(special_tokens)
    print(f"✅ Added {num_added} special tokens")
    print(f"Vocab size: {tokenizer.vocab_size}")
    
    return tokenizer

def test_formatting():
    """Test the dialog-summary style formatting with special tokens."""
    tokenizer = setup_enhanced_tokenizer()
    
    # Example similar to dialog-summary task
    print("\n" + "="*60)
    print("TESTING DIALOG-SUMMARY STYLE FORMATTING")
    print("="*60)
    
    # Test case 1: Simple instruction without input
    instruction1 = "Explain the concept of artificial intelligence"
    response1 = "Artificial intelligence is a field of computer science that focuses on creating systems capable of performing tasks that typically require human intelligence."
    
    formatted1 = f"[START][INST]{instruction1}[/INST][SEP][RESP]{response1}[/RESP][END]"
    
    print("\n📝 Test Case 1: Simple Instruction")
    print("-" * 40)
    print("Instruction:", instruction1)
    print("Response:", response1[:50] + "...")
    print("\nFormatted with tokens:")
    print(formatted1)
    
    # Test case 2: Instruction with input context (like dialog-summary)
    instruction2 = "Summarize the following conversation"
    dialogue = """Chris: This is his part of the conversation.
Antje: This is her part of the conversation.
Chris: He continues the discussion.
Antje: She responds with more details."""
    summary = "Chris and Antje participated in a conversation where they discussed various topics back and forth."
    
    formatted2 = f"[START][INST]{instruction2}[/INST][INPUT]{dialogue}[/INPUT][SEP][RESP]{summary}[/RESP][END]"
    
    print("\n📝 Test Case 2: Dialog-Summary Style (like your image)")
    print("-" * 40)
    print("Instruction:", instruction2)
    print("Dialogue:", dialogue[:60] + "...")
    print("Summary:", summary)
    print("\nFormatted with tokens:")
    print(formatted2[:150] + "..." if len(formatted2) > 150 else formatted2)
    
    # Test tokenization
    print("\n🔧 TOKENIZATION TEST")
    print("-" * 40)
    
    tokens1 = tokenizer.tokenize(formatted1)
    tokens2 = tokenizer.tokenize(formatted2)
    
    print(f"Simple instruction tokens: {len(tokens1)}")
    print(f"Dialog-summary tokens: {len(tokens2)}")
    print(f"Special tokens in sequence: {[t for t in tokens1 if t.startswith('[') and t.endswith(']')]}")
    
    # Show token IDs for special tokens
    print(f"\n🔍 SPECIAL TOKEN IDS")
    print("-" * 40)
    special_token_ids = {}
    for token in ['[START]', '[INST]', '[/INST]', '[INPUT]', '[/INPUT]', '[SEP]', '[RESP]', '[/RESP]', '[END]']:
        token_id = tokenizer.convert_tokens_to_ids(token)
        special_token_ids[token] = token_id
        print(f"{token}: {token_id}")
    
    return tokenizer, special_token_ids

def test_alpaca_formatting():
    """Test Alpaca dataset formatting with enhanced tokens."""
    print("\n" + "="*60)
    print("TESTING ALPACA DATASET FORMATTING")
    print("="*60)
    
    # Mock Alpaca example
    alpaca_example = {
        'instruction': 'Give three tips for staying healthy.',
        'input': '',
        'output': '1. Eat a balanced diet and make sure to include plenty of fruits and vegetables. 2. Exercise regularly to keep your body active and strong. 3. Get enough sleep and maintain a consistent sleep schedule.'
    }
    
    # Format with enhanced tokens (no input)
    formatted = f"[START][INST]{alpaca_example['instruction']}[/INST][SEP][RESP]{alpaca_example['output']}[/RESP][END]"
    
    print("📝 Original Alpaca Format:")
    print(f"Instruction: {alpaca_example['instruction']}")
    print(f"Output: {alpaca_example['output'][:80]}...")
    
    print("\n📝 Enhanced Token Format:")
    print(formatted[:200] + "..." if len(formatted) > 200 else formatted)
    
    # Example with input
    alpaca_with_input = {
        'instruction': 'Analyze the following text for sentiment',
        'input': 'I love this new product! It works amazingly well and exceeded my expectations.',
        'output': 'This text expresses positive sentiment. The words "love", "amazingly well", and "exceeded my expectations" indicate strong satisfaction and enthusiasm.'
    }
    
    formatted_with_input = f"[START][INST]{alpaca_with_input['instruction']}[/INST][INPUT]{alpaca_with_input['input']}[/INPUT][SEP][RESP]{alpaca_with_input['output']}[/RESP][END]"
    
    print(f"\n📝 With Input Context (like dialog-summary):")
    print(f"Instruction: {alpaca_with_input['instruction']}")
    print(f"Input: {alpaca_with_input['input']}")
    print(f"Output: {alpaca_with_input['output'][:60]}...")
    print(f"\nFormatted: {formatted_with_input[:180]}...")

if __name__ == "__main__":
    print("🧪 ENHANCED SPECIAL TOKEN IMPLEMENTATION TEST")
    print("Demonstrating dialog-summary style preprocessing with special tokens")
    
    tokenizer, special_token_ids = test_formatting()
    test_alpaca_formatting()
    
    print("\n" + "="*60)
    print("✅ SUMMARY")
    print("="*60)
    print("✅ Added 9 special tokens for clear instruction-response separation")
    print("✅ Implemented dialog-summary style formatting")
    print("✅ Enhanced token structure: [START][INST]...[/INST][INPUT]...[/INPUT][SEP][RESP]...[/RESP][END]")
    print("✅ Compatible with both simple instructions and context-based tasks")
    print("✅ Ready for instruction fine-tuning with proper Q&A separation")
    print("\n🚀 Use this tokenizer setup in your fine-tuning script!")