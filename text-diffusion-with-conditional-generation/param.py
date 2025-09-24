from continous_diffusion.diffusion import DiffusionModel
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})

model = DiffusionModel(
    embed_dim   = 768,
    hidden_dim  = 3072,
    qkv_dim     = 768,   # total Q/K/V dimension
    num_heads   = 12,    # 768 must be divisible by 12
    cond_dim    = 128,
    n_blocks    = 12,
    tokenizer   = tokenizer,
)

print(f"{model.n_parameters/1e6:.1f}M parameters")  # should be ~130M
