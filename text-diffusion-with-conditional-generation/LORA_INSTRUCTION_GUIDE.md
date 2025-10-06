# LoRA Instruction Finetuning for Text Diffusion Model

This guide walks you through instruction finetuning your 460.19M parameter text diffusion model using LoRA (Low-Rank Adaptation).

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install peft  # For LoRA utilities if needed
pip install datasets transformers  # Already installed
```

### 2. Run Instruction Finetuning

```bash
python instruction_finetune_lora.py \
    --checkpoint ./checkpoints_lr1e-4_fineweb/it010000_0f_1epoch460.19M.pt \
    --dataset tatsu-lab/alpaca \
    --batch_size 32 \
    --learning_rate 5e-4 \
    --epochs 3 \
    --lora_rank 16 \
    --lora_alpha 16.0 \
    --output_dir ./checkpoints_instruction_lora/ \
    --gpu 0
```

### 3. Run Inference

```bash
# Interactive mode
python inference_lora.py \
    --base_checkpoint ./checkpoints_lr1e-4_fineweb/it010000_0f_1epoch460.19M.pt \
    --lora_checkpoint ./checkpoints_instruction_lora/final_lora_r16_instruction_460M.pt \
    --interactive

# Single instruction
python inference_lora.py \
    --base_checkpoint ./checkpoints_lr1e-4_fineweb/it010000_0f_1epoch460.19M.pt \
    --lora_checkpoint ./checkpoints_instruction_lora/final_lora_r16_instruction_460M.pt \
    --instruction "Explain the concept of machine learning in simple terms" \
    --input ""
```

## 📊 LoRA Configuration

### Recommended Settings:

| Component | Rank | Alpha | Target Modules |
|-----------|------|-------|----------------|
| Attention | 16 | 16.0 | W_qkv, W_out |
| Feed-Forward | 16 | 16.0 | feedforward.0, feedforward.2 |

### Parameter Reduction:
- Original model: 460.19M parameters
- LoRA parameters: ~2-5M parameters (95%+ reduction)
- Memory savings: ~75% during training

## 🎯 Supported Datasets

### 1. Alpaca (Default)
```bash
--dataset tatsu-lab/alpaca
```
- 52K instruction-following examples
- Format: Instruction → Input → Output

### 2. OpenOrca
```bash
--dataset Open-Orca/OpenOrca
```
- Large-scale instruction dataset
- System prompts + Human questions + Assistant responses

### 3. Custom Dataset
Create your dataset with `text` field containing formatted instructions:
```
### Instruction:
[Your instruction here]

### Input:
[Optional input]

### Response:
[Expected response]
```

## ⚙️ Simple Configuration Options

### For Limited GPU Memory
```bash
python instruction_finetune_lora.py \
    --batch_size 16 \
    --lora_rank 8 \
    --epochs 2
```

### For Better Performance
```bash
python instruction_finetune_lora.py \
    --batch_size 64 \
    --lora_rank 32 \
    --epochs 5
```

## 📈 Training Monitoring

### Wandb Integration
- Automatic logging to Weights & Biases
- Project: `text-diffusion-instruction-lora`
- Tracks: loss, learning rate, generated samples

### Key Metrics to Watch:
1. **Training Loss**: Should decrease steadily
2. **Generated Text Quality**: Check text samples in callbacks
3. **Learning Rate Schedule**: Warmup + Cosine decay
4. **Memory Usage**: Should be ~75% less than full finetuning

## 🔧 Troubleshooting

### Common Issues:

1. **Out of Memory**
   ```bash
   # Reduce batch size and LoRA rank
   --batch_size 16 --lora_rank 8
   ```

2. **Poor Instruction Following**
   ```bash
   # Increase LoRA rank and training epochs
   --lora_rank 32 --epochs 5 --learning_rate 3e-4
   ```

3. **Catastrophic Forgetting**
   ```bash
   # Lower learning rate and add more warmup
   --learning_rate 1e-4
   ```

### Expected Training Time:
- **Single GPU (3090/4090)**: ~2-4 hours for 3 epochs on Alpaca
- **Memory Usage**: ~12-16GB VRAM (vs 24GB+ for full finetuning)

## 🎯 Performance Expectations

### After LoRA Finetuning:
- **Instruction Following**: Should improve significantly
- **General Text Generation**: Preserved from base model
- **Specific Domain Knowledge**: Enhanced based on training data
- **Response Format**: Better structured outputs

### Example Improvements:
**Before**: Random text generation
**After**: Structured responses to instructions like:
- "Explain X in simple terms"
- "Write a summary of..."
- "Translate the following..."

## 📝 File Structure After Training

```
checkpoints_instruction_lora/
├── latest_lora -> final_lora_r16_instruction_460M.pt
├── lora_r16_002000ba_instruction_460M.pt
├── lora_r16_004000ba_instruction_460M.pt
└── final_lora_r16_instruction_460M.pt
```

Each checkpoint contains:
- LoRA adapted model weights
- LoRA configuration
- Training arguments

## 🚀 Next Steps

1. **Evaluate Performance**: Test on instruction-following benchmarks
2. **Domain Adaptation**: Fine-tune on domain-specific instructions
3. **Multi-turn Conversations**: Extend to chat-like interactions
4. **Deployment**: Create API or web interface for the model

## 📚 References

- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [Alpaca Dataset](https://github.com/tatsu-lab/stanford_alpaca)
- [Text Diffusion Models](https://arxiv.org/abs/2206.10789)