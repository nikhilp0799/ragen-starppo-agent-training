"""
Deploy RAGEN PPO Maze Training to Modal
Simple setup - no WebShop, just maze environment
"""
import modal

# Lightweight image for maze training
image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        # Core ML stack
        "numpy>=1.25.0",
        "torch>=2.0.0",
        "transformers>=4.35.0",
        "datasets>=2.14.0",
        "tqdm>=4.66.0",
        "pyyaml>=6.0",
        "accelerate>=0.24.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "gym==0.24.0",  # For maze environment
    )
)

app = modal.App("ragen-ppo-maze", image=image)
volume = modal.Volume.from_name("ragen-outputs", create_if_missing=True)

@app.function(
    gpu="A10G",  # Cheaper GPU, sufficient for 0.5B model
    timeout=7200,  # 2 hours
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/outputs": volume},
)
def train(code_tar: bytes, config_yaml: str):
    """Run PPO maze training"""
    import subprocess
    import sys
    import os
    import tarfile
    import io

    print("="*60, flush=True)
    print("🤖 PPO MAZE TRAINING ON MODAL", flush=True)
    print("="*60, flush=True)

    # Extract code
    print("\n📦 Extracting code...", flush=True)
    tar = tarfile.open(fileobj=io.BytesIO(code_tar))
    tar.extractall("/root")

    # Navigate to work directory
    os.chdir("/root/week_06")
    sys.path.insert(0, "/root/week_06")

    # Write config
    print("📝 Writing config...", flush=True)
    with open("configs/maze_ppo_test.yaml", "w") as f:
        f.write(config_yaml)

    # Show environment
    print(f"\n🐍 Python: {sys.version}", flush=True)
    print(f"📂 Working directory: {os.getcwd()}", flush=True)

    # Install package in development mode
    print("\n📦 Installing package...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-e", "."], check=True)

    # Run training
    print("\n🚀 Starting PPO training...", flush=True)
    cmd = [
        sys.executable, "-m", "ragen.train_ragen",
        "--config", "configs/maze_ppo_test.yaml",
        "--output_dir", "/outputs/maze_ppo_test"
    ]

    print(f"Command: {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, capture_output=False, text=True)

    # Commit outputs
    print("\n💾 Committing outputs to volume...", flush=True)
    volume.commit()

    print("\n✅ Training complete!", flush=True)
    return result.returncode


@app.local_entrypoint()
def main():
    """Entry point to run PPO training"""
    import tarfile
    import io
    import yaml

    print("🎯 Preparing PPO maze training...")

    # Create tar of code
    print("📦 Creating code archive...")
    tar_buffer = io.BytesIO()
    with tarfile.open(fileobj=tar_buffer, mode='w') as tar:
        # Add essential directories
        tar.add("ragen", arcname="week_06/ragen")
        tar.add("tinyzero", arcname="week_06/tinyzero")
        tar.add("configs", arcname="week_06/configs")

        # Add setup files if they exist
        try:
            tar.add("setup.py", arcname="week_06/setup.py")
        except:
            pass
        try:
            tar.add("requirements.txt", arcname="week_06/requirements.txt")
        except:
            pass

    code_tar = tar_buffer.getvalue()

    # Read config
    print("📝 Reading config...")
    with open("configs/maze_ppo_test.yaml") as f:
        config_yaml = f.read()

    # Deploy and run
    print("🚀 Deploying to Modal...")
    train.remote(code_tar, config_yaml)
    print("✅ Done!")
