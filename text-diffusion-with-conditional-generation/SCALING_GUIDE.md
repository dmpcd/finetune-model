# 🚀 Model Scaling Guide

## 📊 What's Changed

I've updated `training_senum.py` to support **intelligent model scaling** with **automatic hyperparameter adjustment**. Here's what happens when you increase embedding dimensions:

### 🎛️ **Automatic Scaling Rules**

| Component | Scaling Rule | Reasoning |
|-----------|--------------|-----------|
| **Hidden Dim** | `4x embed_dim` | Standard transformer architecture (GPT-2, BERT) |
| **QKV Dim** | `= embed_dim` | Efficient attention computation |
| **Attention Heads** | `~64 dims/head` | Optimal attention head size |
| **Conditioning** | Proportional | Maintains balance |
| **Layers** | More for larger models | Increased expressiveness |

### 🎯 **Model Size Options**

| Size | Embed Dim | Hidden Dim | Heads | Blocks | Params | Use Case |
|------|-----------|------------|-------|--------|--------|----------|
| **Small** | 384 | 512 | 6 | 8 | ~21M | Testing, fast iteration |
| **Medium** ⭐ | 512 | 2048 | 8 | 10 | ~70M | **Recommended balance** |
| **Large** | 640 | 2560 | 10 | 12 | ~140M | High quality results |
| **XL** | 768 | 3072 | 12 | 14 | ~280M | Maximum quality |

### ⚙️ **Auto-Adjusted Hyperparameters**

Larger models automatically get:
- **Lower learning rates** (more stable training)
- **Smaller batch sizes** (memory management)
- **Longer warmup** (better convergence)
- **Gentler gradient clipping** (stability)

| Model Size | Learning Rate | Batch Size | Warmup % | Grad Clip |
|------------|---------------|------------|----------|-----------|
| Small (~21M) | 2e-4 | 8 | 15% | 1.0 |
| Medium (~70M) | 1.5e-4 | 6 | 20% | 1.0 |
| Large (~140M) | 1e-4 | 4 | 25% | 0.5 |
| XL (~280M) | 8e-5 | 3 | 30% | 0.3 |

## 🔧 **How to Use**

### 1. **Choose Model Size**
Edit `training_senum.py` and uncomment your desired configuration in `get_optimized_model_config()`:

```python
# === MEDIUM (~70M params) - RECOMMENDED ⭐ ===
embed_dim = 512       
hidden_dim = 2048     
qkv_dim = 512         
num_heads = 8         
cond_dim = 128        
n_blocks = 10         
```

### 2. **Run Training**
```bash
python training_senum.py
```

### 3. **Monitor Progress**
The script will automatically:
- ✅ Show model architecture summary
- ✅ Display scaled hyperparameters  
- ✅ Log to Weights & Biases
- ✅ Adjust memory usage

## 📈 **Expected Results**

### **Memory Usage**
- **Small (21M)**: ~2-3GB VRAM
- **Medium (70M)**: ~4-6GB VRAM  ⭐
- **Large (140M)**: ~8-12GB VRAM
- **XL (280M)**: ~16-24GB VRAM

### **Training Speed**
- **Small**: ~500 steps/hour
- **Medium**: ~200 steps/hour ⭐
- **Large**: ~100 steps/hour  
- **XL**: ~50 steps/hour

### **Quality Expectations**
- **Small**: Good for testing, basic quality
- **Medium**: **Best balance** - good quality, reasonable speed
- **Large**: Better text coherence and creativity
- **XL**: Highest quality, slower training

## 🎯 **Recommendations**

### 🥇 **For Most Users: MEDIUM (70M)**
- Perfect balance of quality vs speed
- Fits on most modern GPUs
- Good training dynamics
- Professional-quality results

### 🥈 **For Quick Testing: SMALL (21M)**
- Fast iteration cycles
- Low memory requirements
- Good for debugging

### 🥉 **For High Quality: LARGE (140M)**
- Better text generation
- Requires good GPU (8GB+ VRAM)
- Longer training time

## 🔄 **Switching Between Sizes**

Simply edit the `get_optimized_model_config()` function:

1. **Comment out** current configuration
2. **Uncomment** desired configuration  
3. **Run** the script
4. All hyperparameters adjust automatically! 🎉

## 🐛 **Troubleshooting**

### Out of Memory Error
- Choose smaller model size
- Reduce batch size manually
- Use gradient checkpointing

### Slow Training
- Use MEDIUM size for best balance
- Enable mixed precision (already enabled)
- Ensure CUDA is available

### Poor Quality
- Try LARGE or XL model sizes
- Increase training steps
- Check dataset quality
