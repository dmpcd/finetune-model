# Add this to your training script to manually save model weights
# This avoids the Composer optimizer state saving bug

# At the end of training.py, add:
def manual_save_model(model, epoch, save_dir="./checkpoints"):
    """Manually save model weights to avoid Composer optimizer state bug"""
    import os
    os.makedirs(save_dir, exist_ok=True)
    
    model_filename = f"ep{epoch}_{model.n_parameters/1e6:.2f}M.pt"
    save_path = os.path.join(save_dir, model_filename)
    
    # Save only the model state dict (not optimizer)
    torch.save(model.state_dict(), save_path)
    print(f"✅ Model weights saved to: {save_path}")
    
    # Also save as 'latest' for easy loading
    latest_path = os.path.join(save_dir, "latest.pt")
    torch.save(model.state_dict(), latest_path)
    print(f"✅ Latest model saved to: {latest_path}")

# Add this at the end of trainer.fit():
try:
    trainer.fit()
finally:
    # Save the model manually regardless of what happens
    manual_save_model(model, trainer.state.timestamp.epoch.value)
