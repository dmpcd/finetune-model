#!/usr/bin/env python3
"""
Setup script for Weights & Biases integration.
Run this script before training to authenticate with wandb.
"""

import wandb
import os
import sys

def setup_wandb():
    """Setup wandb authentication and test connection."""
    print("Setting up Weights & Biases...")
    
    # Check if user is already logged in
    try:
        api = wandb.Api()
        user = api.viewer
        print(f"Already logged in as: {user['username']}")
        return True
    except Exception:
        print("Not logged in to wandb.")
    
    # Prompt for login
    print("\nPlease log in to Weights & Biases:")
    print("1. Go to https://wandb.ai/authorize")
    print("2. Copy your API key")
    print("3. Paste it below (or press Enter to open browser login)")
    
    api_key = input("\nEnter your wandb API key (or press Enter): ").strip()
    
    if api_key:
        # Login with API key
        try:
            wandb.login(key=api_key)
            print("Successfully logged in with API key!")
            return True
        except Exception as e:
            print(f"Failed to login with API key: {e}")
            return False
    else:
        # Browser login
        try:
            wandb.login()
            print("Successfully logged in!")
            return True
        except Exception as e:
            print(f"Failed to login: {e}")
            return False

def test_wandb_connection():
    """Test wandb connection with a dummy run."""
    print("\nTesting wandb connection...")
    try:
        # Create a test run
        run = wandb.init(
            project="test-connection",
            name="connection-test",
            tags=["test"],
            mode="online"  # Ensure we're actually connecting to wandb
        )
        
        # Log a test metric
        wandb.log({"test_metric": 1.0})
        
        # Finish the run
        wandb.finish()
        
        print("✓ Wandb connection test successful!")
        return True
        
    except Exception as e:
        print(f"✗ Wandb connection test failed: {e}")
        return False

def main():
    """Main setup function."""
    print("Weights & Biases Setup for Text Diffusion Project")
    print("=" * 50)
    
    # Setup wandb authentication
    if not setup_wandb():
        print("Failed to setup wandb authentication.")
        sys.exit(1)
    
    # Test connection
    if not test_wandb_connection():
        print("Wandb connection test failed. Training may not log properly.")
        sys.exit(1)
    
    print("\n" + "=" * 50)
    print("✓ Wandb setup complete!")
    print("You can now run training.py to start training with wandb logging.")
    print("\nUseful wandb commands:")
    print("  wandb login              - Re-authenticate")
    print("  wandb sync <run_dir>     - Sync offline runs")
    print("  wandb offline            - Set offline mode")
    print("  wandb online             - Set online mode")

if __name__ == "__main__":
    main()
