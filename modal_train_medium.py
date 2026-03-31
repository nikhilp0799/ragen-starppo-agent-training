"""
Deploy RAGEN with Medium WebShop to Modal
Simple environment for debugging training pipeline
"""
import modal

# Simple image without Java/WebShop (don't need it for medium)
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
    )
)

app = modal.App("ragen-medium-webshop", image=image)
volume = modal.Volume.from_name("ragen-outputs", create_if_missing=True)

@app.function(
    gpu="H100",
    timeout=7200,  # 2 hours should be enough
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/outputs": volume},
)
def train(code_tar: bytes, data_tar: bytes, config_yaml: str):
    """Run RAGEN training on Medium WebShop"""
    import subprocess
    import sys
    import os
    import tarfile
    import io

    print("="*60, flush=True)
    print("🤖 RAGEN + MEDIUM WEBSHOP ON H100", flush=True)
    print("="*60, flush=True)

    # Extract code
    print("\n📦 Extracting code...", flush=True)
    with tarfile.open(fileobj=io.BytesIO(code_tar), mode='r') as tar:
        tar.extractall('/root/work')

    # Extract data
    print("\n📦 Extracting data...", flush=True)
    with tarfile.open(fileobj=io.BytesIO(data_tar), mode='r') as tar:
        tar.extractall('/root/work')

    # Install package
    print("\n📥 Installing RAGEN...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-e", "/root/work"], check=True)

    # Save config
    config_path = '/root/work/configs/ragen_medium_webshop.yaml'
    with open(config_path, 'w') as f:
        f.write(config_yaml)

    print("\n" + "="*60, flush=True)
    print("🚀 STARTING TRAINING", flush=True)
    print("="*60, flush=True)

    # Run training
    os.chdir('/root/work')
    result = subprocess.run(
        [sys.executable, "-m", "ragen.train_ragen", "--config", config_path, "--output_dir", "/outputs/medium_webshop"],
        capture_output=False,
        text=True
    )

    if result.returncode != 0:
        print(f"\n⚠️ Training failed with code {result.returncode}", flush=True)
        sys.exit(result.returncode)

    print("\n✓ Training complete!", flush=True)


@app.local_entrypoint()
def main():
    """Package and deploy training"""
    import tarfile
    import io
    from pathlib import Path

    print("📦 Packaging code...")
    code_buffer = io.BytesIO()
    with tarfile.open(fileobj=code_buffer, mode='w') as tar:
        # Add source files
        for pattern in ['ragen/**/*.py', 'tinyzero/**/*.py', 'configs/*.yaml', 'setup.py']:
            for file_path in Path('.').glob(pattern):
                if '__pycache__' not in str(file_path):
                    tar.add(file_path)

    print("📦 Packaging data...")
    data_buffer = io.BytesIO()
    with tarfile.open(fileobj=data_buffer, mode='w') as tar:
        tar.add('data/medium_webshop_train.json')
        tar.add('data/medium_webshop_eval.json')

    print("📦 Reading config...")
    with open('configs/ragen_medium_webshop.yaml', 'r') as f:
        config_yaml = f.read()

    print("🚀 Deploying to Modal...")
    train.remote(code_buffer.getvalue(), data_buffer.getvalue(), config_yaml)
