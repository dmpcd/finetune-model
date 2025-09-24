# %% training.py
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR  # <-- single LambdaLR scheduler
from torch.optim.lr_scheduler import LinearLR,SequentialLR, CosineAnnealingLR

from continous_diffusion.diffusion import DiffusionModel
from continous_diffusion.callbacks import SchedulerUpdater, PlottingData, WriteText, FindUnused, WandbLogger

from datasets import load_dataset
from transformers import AutoTokenizer
import composer
from composer.loggers import WandBLogger
from composer.algorithms import GradientClipping
import wandb
from wandb_config import WANDB_CONFIG, LOG_FREQUENCIES, get_run_name, get_wandb_tags

import os
import sys

if __name__ == "__main__":
    # Set CUDA device to GPU 1
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    # dataset = load_dataset("roneneldan/TinyStories")['train']
    
    dataset = load_dataset("HuggingFaceFW/fineweb", "sample-10BT", split="train[:5000000]")  # 5M examples

    tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")  # or any suitable tokenizer
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    print(f"vocab_size: {tokenizer.vocab_size}")

    # tokenizer = AutoTokenizer.from_pretrained("gpt2")
    # if tokenizer.pad_token is None:
    #     tokenizer.add_special_tokens({'pad_token': '<|pad|>'})
    # print(f"vocab_size: {tokenizer.vocab_size}")
    
    def tokenize_function(examples):
        # return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=512)
    tokenized_datasets = dataset.map(tokenize_function, batched=True)
    tokenized_datasets.set_format("torch")  

    # device="cuda" if torch.cuda.is_available() else "cpu"
    # %%
    # embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks = 64, 1024, 1024, 8, 128, 8 #paper parameters (not sure about qkv_dim)  
    embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks = 512, 2048, 512, 8, 128, 10 # 460M parameters
    # embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks = 64, 256, 2048, 16, 128, 20  
    # embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks = 64, 256, 1024, 16, 64, 8  # Smaller model (~70M parameters)
    # embed_dim, hidden_dim, qkv_dim, num_heads, cond_dim, n_blocks = 64, 128, 512, 8, 64, 2  # Even smaller (~5M parameters)  
    model=DiffusionModel(embed_dim,hidden_dim,qkv_dim,num_heads,cond_dim,n_blocks,tokenizer,p_self_cond=0.5)

    print(f"n parameters:{model.n_parameters/1e6}M")
    
    train_split = tokenized_datasets
    # val_split = tokenized_datasets['validation']
    
    # Initialize Weights & Biases
    dataset_name = "FineWeb"
    
    # Handle Wandb authentication for nohup/background execution
    try:
        wandb.init(
            project=WANDB_CONFIG["project"],
            entity=WANDB_CONFIG["entity"],
            config={
                "embed_dim": embed_dim,
                "hidden_dim": hidden_dim,
                "qkv_dim": qkv_dim,
                "num_heads": num_heads,
                "cond_dim": cond_dim,
                "n_blocks": n_blocks,
                "n_parameters_millions": model.n_parameters/1e6,
                "p_self_cond": 0.5,
                "p_mask_cond": 0.0,
                "p_mask": 0,
                "prefix": 0,
                "max_length": 512,
                "dataset": dataset_name,
                "tokenizer": "google-bert/bert-base-uncased",
            },
            name=get_run_name(model.n_parameters/1e6),
            tags=get_wandb_tags(dataset_name),
            notes=WANDB_CONFIG["notes"],
            save_code=WANDB_CONFIG["save_code"],
            mode="online"  # Force online mode if API key is set
        )
        print("✅ Wandb initialized successfully!")
    except Exception as e:
        print(f"⚠️ Wandb initialization failed: {e}")
        print("🔄 Continuing training without Wandb logging...")
        wandb.init(mode="disabled")  # Disable Wandb if authentication fails
    # model.load_state_dict(torch.load('checkpoints/ep1_0.961538M'))
    # model=torch.compile(model)

    # %%
    # Use a global batch size of 64
    sampler = composer.utils.dist.get_sampler(train_split)
    train_loader = DataLoader(train_split, batch_size=64, sampler=sampler)  # Reduced batch size for memory efficiency

    base_lr = 1e-4
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        betas=(0.9, 0.95),  # Recommended betas for diffusion LMs
        eps=1e-8,
        weight_decay=0.05    # Weight decay for regularization
    )
    iters_per_epoch = len(train_loader)
    print(f"iters per epoch: {iters_per_epoch}")

    n_iters = iters_per_epoch  # Exactly 1 epoch
    warmup_frac = 0.1           
    warmup_iters = int(n_iters * warmup_frac)
    min_lr_start = 1e-6  # Start from very low LR
    final_lr = base_lr * 0.1  # Reduced from 0.05 to 0.1 for gentler decay
    
    # start_factor scales from min_lr_start -> peak lr
    start_factor = min_lr_start / base_lr
    warmup_scheduler = LinearLR(optimizer, start_factor=start_factor, end_factor=1.0, total_iters=warmup_iters)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=n_iters - warmup_iters, eta_min=final_lr)
    lr_scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_iters])

    # callbacks=[PlottingData(200,model),SchedulerUpdater(200,model),WriteText(1000,model),LRMonitor(50)]

    # total_steps = n_epochs * len(train_loader)
    # warmup_steps = max(1, int(total_steps * warmup_duration))

    # def lr_lambda(step_idx: int):
    #     # Linear warmup from start_factor -> 1.0
    #     if step_idx < warmup_steps:
    #         return start_factor + (1.0 - start_factor) * (step_idx / warmup_steps)
    #     # Smooth exponential decay from 1.0 -> final_lr_factor over the remaining steps
    #     remaining = max(1, total_steps - warmup_steps)
    #     progress = (step_idx - warmup_steps) / remaining
    #     return final_lr_factor ** progress

    # lr_scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

    # Update wandb config with training hyperparameters
    wandb.config.update({
        "batch_size": 64,  # Updated to match actual batch size
        "learning_rate": base_lr,  # Now 1e-4
        "n_iters": n_iters,
        "warmup_duration": warmup_iters,
        "optimizer": "AdamW",
        "lr_scheduler": "LinearLR+CosineLR",
        "device_train_microbatch_size": 16,
    })

    callbacks = [
        PlottingData(LOG_FREQUENCIES["plot_frequency"], model),
        SchedulerUpdater(LOG_FREQUENCIES["scheduler_update_frequency"], model),
        WriteText(LOG_FREQUENCIES["text_generation_frequency"], model),
        WandbLogger(LOG_FREQUENCIES["wandb_log_frequency"])
    ]
    
    # Weights & Biases logger
    run_name = f"{model.n_parameters/1e6:.2f}M_{n_iters}it_fineweb"
    wandb_logger = WandBLogger(project=f"{model.n_parameters/1e6:.2f}M_text-diffusion-fineweb", name=run_name, log_artifacts=False)


    # Check hardware support for mixed precision
    bf16_supported = torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False
    precision = 'amp_bf16' if bf16_supported else 'amp_fp16'
    print(f"Using mixed precision: {precision}")

    # %%
    trainer = composer.Trainer(
        model=model,
        train_dataloader=train_loader,
        eval_dataloader=None,
        max_duration=f'{n_iters}ba',
        device='gpu',
        callbacks=callbacks,
        precision=precision,
        optimizers=optimizer,
        loggers=[wandb_logger],
        run_name=run_name,
        schedulers=lr_scheduler,           
        step_schedulers_every_batch=True,         # step once per optimizer step
        save_folder="./checkpoints_lr1e-4_fineweb/",
        save_filename="it{batch:06d}_0f_1epoch" + f"{model.n_parameters/1e6:.2f}M.pt",
        save_latest_filename="latest",
        save_overwrite=True,
        save_num_checkpoints_to_keep=3,
        save_interval='10000ba',
        save_weights_only=True,  # Fix: Only save model weights, not optimizer state
        algorithms=[FindUnused(), GradientClipping(clipping_type='norm', clipping_threshold=1.0)],
        device_train_microbatch_size=16  # Correct parameter for gradient accumulation
    )

    trainer.fit()
    
    # Finish the wandb run
    wandb.finish()
    print("✅ Pretraining completed!")
