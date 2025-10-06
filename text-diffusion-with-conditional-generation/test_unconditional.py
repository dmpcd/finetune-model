import torch
from transformers import AutoTokenizer
from torch.distributions.categorical import Categorical
from continous_diffusion.diffusion import DiffusionModel

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})

# Use the correct anti-overfitting model config:
embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks = 256, 2048, 2048, 16, 128, 24
model = DiffusionModel(
    embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks, 
    tokenizer, p_self_cond=0.3
).to(device)

# checkpoint_path = "text-diffusion-with-conditional-generation/final_model_ultra_146.2M.pt"  # Update to your checkpoint filename
# checkpoint = torch.load(checkpoint_path, map_location=device)

# # Fix: Only load the model_state_dict if present
# if "model_state_dict" in checkpoint:
#     model.load_state_dict(checkpoint["model_state_dict"])
# elif "state_dict" in checkpoint:
#     model.load_state_dict(checkpoint["state_dict"])
# else:
#     model.load_state_dict(checkpoint)
# model.eval()

# with torch.no_grad():
#     model.generate_text(batch_size=1, text_lenght=128, n_steps=100)

print(model.n_parameters / 1e6, "M parameters")