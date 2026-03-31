"""
Deploy RAGEN WebShop PPO Training to Modal
Following RAGEN paper specifications exactly
"""
import modal

# Complete image with Java 21 for WebShop
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install(
        "git", "wget", "gnupg", "software-properties-common",
        "ca-certificates", "curl"
    )
    .run_commands(
        # Install Java 21
        "mkdir -p /etc/apt/keyrings",
        "wget -O - https://packages.adoptium.net/artifactory/api/gpg/key/public | tee /etc/apt/keyrings/adoptium.asc",
        "echo 'deb [signed-by=/etc/apt/keyrings/adoptium.asc] https://packages.adoptium.net/artifactory/deb bookworm main' | tee /etc/apt/sources.list.d/adoptium.list",
        "apt-get update",
        "apt-get install -y temurin-21-jdk",
    )
    .pip_install(
        # Core ML
        "numpy>=1.25.0",
        "torch>=2.0.0",
        "transformers>=4.35.0",
        "datasets>=2.14.0",
        "tqdm>=4.66.0",
        "pyyaml>=6.0",
        "accelerate>=0.24.0",

        # WebShop dependencies
        "faiss-cpu>=1.7.0",
        "pyserini",
        "gym==0.24.0",
        "spacy>=3.6.0",
        "flask==2.1.2",
        "Werkzeug==2.0.3",
        "beautifulsoup4",
        "rank-bm25",
        "nltk",
        "cleantext",
        "requests",
        "scikit-learn",
        "pandas",
        "selenium",
        "gdown",
        "rich",
        "thefuzz",
        "python-Levenshtein",
    )
    .run_commands("python -m spacy download en_core_web_sm")
)

app = modal.App("ragen-webshop-ppo", image=image)
volume = modal.Volume.from_name("ragen-outputs", create_if_missing=True)

@app.function(
    gpu="H100",
    timeout=14400,  # 4 hours
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/outputs": volume},
)
def train(code_tar: bytes, config_yaml: str):
    """Run RAGEN PPO training on WebShop"""
    import subprocess
    import sys
    import os
    import tarfile
    import io

    print("="*60, flush=True)
    print("🤖 RAGEN WebShop PPO Training (RAGEN Paper Specs)", flush=True)
    print("="*60, flush=True)

    # Extract code
    print("\n📦 Extracting code...", flush=True)
    tar = tarfile.open(fileobj=io.BytesIO(code_tar))
    tar.extractall("/root")
    tar.close()

    # Write config
    os.makedirs("/root/week_06/configs", exist_ok=True)
    with open("/root/week_06/configs/ragen_webshop_ppo.yaml", "w") as f:
        f.write(config_yaml)

    # Install package
    print("\n📦 Installing package...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-e", "/root/week_06"],
        check=True
    )

    # Setup WebShop
    print("\n📥 Setting up WebShop...", flush=True)
    webshop_dir = "/root/WebShop"

    # Clone WebShop (force fresh clone)
    print("  Cloning WebShop repository...", flush=True)
    if os.path.exists(webshop_dir):
        import shutil
        shutil.rmtree(webshop_dir)
    subprocess.run([
        "git", "clone",
        "https://github.com/princeton-nlp/WebShop.git",
        webshop_dir
    ], check=True)

    # Copy extracted data files to WebShop directory
    import shutil
    data_files = [
        'items_shuffle_1000.json',
        'items_human_ins.json',
        'items_ins_v2_1000.json'
    ]

    os.makedirs(os.path.join(webshop_dir, "data"), exist_ok=True)

    for data_file in data_files:
        data_source = f"/root/webshop_data/{data_file}"
        data_dest = os.path.join(webshop_dir, f"data/{data_file}")

        if os.path.exists(data_source):
            shutil.copy(data_source, data_dest)
            print(f"✓ Copied {data_file}", flush=True)
        else:
            print(f"❌ Missing {data_file}!", flush=True)
            print(f"  Looking for: {data_source}", flush=True)
            subprocess.run(["ls", "-la", "/root/webshop_data/"], flush=True)
            return {"status": "failed", "exit_code": -1}

    os.chdir(webshop_dir)

    # Build indexes
    print("  Building search indexes...", flush=True)
    sys.path.insert(0, webshop_dir)

    from web_agent_site.utils import DEFAULT_FILE_PATH
    from web_agent_site.engine.engine import load_products
    import json

    print("  Loading products...", flush=True)
    all_products, *_ = load_products(
        filepath=DEFAULT_FILE_PATH,
        num_products=100,
        human_goals=True
    )

    print("  Creating index documents...", flush=True)
    os.makedirs("search_engine/resources_100", exist_ok=True)

    docs = []
    for p in all_products:
        option_texts = []
        options = p.get('options', {})
        for option_name, option_contents in options.items():
            option_contents_text = ', '.join(option_contents)
            option_texts.append(f'{option_name}: {option_contents_text}')
        option_text = ', and '.join(option_texts)

        doc = {
            'id': p['asin'],
            'contents': ' '.join([
                p['Title'],
                p['Description'],
                p['BulletPoints'][0] if p.get('BulletPoints') else '',
                option_text,
            ]).lower()
        }
        docs.append(doc)

    with open('search_engine/resources_100/documents.jsonl', 'w') as f:
        for doc in docs:
            f.write(json.dumps(doc) + '\n')

    print("  Building Lucene index...", flush=True)
    subprocess.run([
        sys.executable, "-m", "pyserini.index.lucene",
        "--collection", "JsonCollection",
        "--input", "search_engine/resources_100",
        "--index", "search_engine/indexes_100",
        "--generator", "DefaultLuceneDocumentGenerator",
        "--threads", "1",
        "--storePositions", "--storeDocvectors", "--storeRaw"
    ], check=True, cwd=webshop_dir)

    print("✓ Indexes built!", flush=True)

    # Setup environment
    sys.path.insert(0, webshop_dir)
    os.environ['PYTHONPATH'] = f"{webshop_dir}:" + os.environ.get('PYTHONPATH', '')
    os.chdir("/root/week_06")

    # Verify setup
    print("\n🔍 Verifying environment...", flush=True)
    result = subprocess.run(["java", "-version"], capture_output=True, text=True)
    java_version = result.stderr.split('version')[1].split()[0] if 'version' in result.stderr else 'unknown'
    print(f"✓ Java: {java_version}", flush=True)

    # Train
    print("\n" + "="*60, flush=True)
    print("🚀 STARTING RAGEN PPO TRAINING", flush=True)
    print("="*60, flush=True)
    print(flush=True)

    result = subprocess.run([
        sys.executable, "-u", "-m", "ragen.train_ragen",
        "--config", "configs/ragen_webshop_ppo.yaml",
        "--output_dir", "/outputs/webshop_ppo",
        "--skip-initial-eval"
    ], cwd="/root/week_06")

    if result.returncode != 0:
        print(f"\n❌ Training failed with code {result.returncode}", flush=True)
        return {"status": "failed", "exit_code": result.returncode}

    print("\n🎉 Training completed successfully!", flush=True)
    volume.commit()

    return {"status": "completed", "exit_code": 0}


@app.local_entrypoint()
def main():
    import tarfile
    import io
    from pathlib import Path

    print("\n📦 Packaging code...")

    if not Path("ragen").exists():
        print("❌ Must run from week_06/ directory!")
        return

    # Create tar
    tar_buffer = io.BytesIO()
    with tarfile.open(fileobj=tar_buffer, mode='w:gz') as tar:
        tar.add('tinyzero', arcname='week_06/tinyzero')
        tar.add('ragen', arcname='week_06/ragen')
        tar.add('setup.py', arcname='week_06/setup.py')

        # Add WebShop data files (use non-conflicting path)
        webshop_data_dir = Path("../WebShop/data")
        data_files = [
            'items_shuffle_1000.json',
            'items_human_ins.json',
            'items_ins_v2_1000.json'
        ]

        for data_file in data_files:
            data_path = webshop_data_dir / data_file
            if data_path.exists():
                print(f"  Including {data_file}...")
                tar.add(str(data_path), arcname=f'webshop_data/{data_file}')
            else:
                print(f"  ⚠️ {data_file} not found locally")

    code_tar = tar_buffer.getvalue()
    print(f"✓ Code packaged: {len(code_tar)/1024/1024:.1f} MB")

    # Read config
    with open("configs/ragen_webshop_ppo.yaml") as f:
        config_yaml = f.read()

    print("\n🚀 Deploying to Modal (H100)...")
    print("   Config: RAGEN WebShop PPO (Paper Specifications)")
    print("   - Model: Qwen2.5-3B-Instruct")
    print("   - Algorithm: PPO with GAE (γ=1.0, λ=1.0)")
    print("   - Rollouts: 8 prompts × 16 rollouts per prompt")
    print("   - Max turns: 5, Max actions: 10")
    print("   - Steps: 100 iterations")
    print()

    result = train.remote(code_tar, config_yaml)

    if result.get("status") == "completed":
        print("\n🎉 Training completed successfully!")
        print("\n📥 Download results:")
        print("   modal volume get ragen-outputs /outputs/webshop_ppo ./webshop_ppo_results")
    else:
        print(f"\n⚠️ Training failed: {result}")


if __name__ == "__main__":
    main()
