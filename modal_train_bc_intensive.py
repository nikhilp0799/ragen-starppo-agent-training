"""
3-Stage BC-INTENSIVE Curriculum Training for WebShop RAGEN
PUSHING BC TRAINING TO THE LIMIT

Stage 0: SimpleMockWebShop (5 products) - 100 BC steps (2x increase)
Stage 1: Simple100WebShop (100 products) - 150 BC steps (3x increase)
Stage 2: Medium200WebShop (200 products) - 300 BC steps (3x increase from baseline)

Strategy: Since we got 10% success with just 100 BC steps on Stage 2,
let's push BC much harder before attempting PPO.

Each stage:
1. INTENSIVE BC training on expert demonstrations
2. Evaluation
3. Checkpoint saving
"""

import modal
import sys
from pathlib import Path

# Modal setup - H100 GPU with PyTorch 2.1.0 + CUDA 12.1
app = modal.App("webshop-bc-intensive")

# Create image with H100-compatible PyTorch
image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch==2.1.0",
        index_url="https://download.pytorch.org/whl/cu121",  # CUDA 12.1 for H100
    )
    .pip_install(
        "transformers==4.37.0",
        "accelerate==0.27.0",
        "numpy==1.24.3",
        "gym==0.26.2",
    )
)


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,  # 1 hour timeout
)
def train_curriculum(code_tar: bytes):
    """Run 3-stage curriculum training."""
    import torch
    import numpy as np
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import json
    import tarfile
    import io

    # Extract code
    print("\n📦 Extracting code...", flush=True)
    tar = tarfile.open(fileobj=io.BytesIO(code_tar))
    tar.extractall("/root")
    tar.close()

    # Add to path
    sys.path.insert(0, "/root/week_06")

    from ragen.environments.simple_webshop_mock import SimpleMockWebShop
    from ragen.environments.simple_100_webshop import Simple100WebShop, get_expert_demonstrations as get_simple_demos
    from ragen.environments.medium_200_webshop import Medium200WebShop, get_expert_demonstrations as get_medium_demos

    print("="*80)
    print("CURRICULUM TRAINING - 3 STAGES")
    print("="*80)

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # Load model and tokenizer
    model_name = "Qwen/Qwen2.5-3B-Instruct"
    print(f"\nLoading model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,  # More stable than float16 on H100
        device_map="auto",
    )

    # Ensure padding token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id

    print(f"Model loaded: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters")

    # Training hyperparameters - BC INTENSIVE
    bc_steps_s0 = 100  # Stage 0: 2x increase from baseline 50
    bc_steps_s1 = 150  # Stage 1: 3x increase from baseline 50
    bc_steps_s2 = 300  # Stage 2: 3x increase from baseline 100
    batch_size = 4
    learning_rate = 1e-5

    def evaluate(env, model, tokenizer, num_episodes=20):
        """Evaluate model on environment."""
        successes = 0
        total_reward = 0.0

        for ep in range(num_episodes):
            obs = env.reset()
            done = False
            episode_reward = 0.0

            instruction = obs.get('instruction', obs)
            observation = obs.get('observation', obs) if isinstance(obs, dict) else obs

            step = 0
            while not done and step < 3:
                # Create prompt
                prompt = f"{instruction}\n{observation}\nAction:"

                # Tokenize
                inputs = tokenizer(
                    prompt,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512
                ).to(model.device)

                # Generate action
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=50,
                        do_sample=True,
                        temperature=0.7,
                        pad_token_id=tokenizer.pad_token_id,
                    )

                # Decode action
                action_text = tokenizer.decode(
                    outputs[0][inputs['input_ids'].shape[1]:],
                    skip_special_tokens=True
                ).strip()

                # Take step
                result = env.step(action_text)
                if len(result) == 4:
                    obs, reward, done, info = result
                else:
                    obs, reward, done = result[0], result[1], result[2]
                    info = {}

                observation = obs if not isinstance(obs, dict) else obs.get('observation', obs)
                episode_reward += reward
                step += 1

            if episode_reward > 1.5:  # Success threshold
                successes += 1
            total_reward += episode_reward

        success_rate = successes / num_episodes * 100
        avg_reward = total_reward / num_episodes

        return success_rate, avg_reward

    def bc_train(model, tokenizer, demos, optimizer, num_steps, stage_name):
        """BC training with immediate backward passes."""
        model.train()

        for step in range(num_steps):
            # Sample batch of demonstrations
            batch = np.random.choice(demos, size=min(batch_size, len(demos)), replace=False)

            total_loss = 0.0
            for demo in batch:
                instruction = demo['instruction']
                actions = demo['actions']

                # Create training sequence
                for i, action in enumerate(actions):
                    # Simplified obs for training
                    if i == 0:
                        obs_text = f"Instruction: {instruction}\nWhat do you want to search for?"
                    elif i == 1:
                        obs_text = f"Search results shown\nWhich product do you want to view?"
                    else:
                        obs_text = f"You are viewing a product\nDo you want to buy it?"

                    prompt = f"{obs_text}\nAction: {action}"

                    # Tokenize
                    inputs = tokenizer(
                        prompt,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=512
                    ).to(model.device)

                    # Forward pass
                    outputs = model(**inputs, labels=inputs['input_ids'])
                    loss = outputs.loss

                    # Backward pass IMMEDIATELY after each example
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item()

            if (step + 1) % 10 == 0:
                avg_loss = total_loss / (len(batch) * 3)  # 3 actions per demo
                print(f"  Step {step+1}/{num_steps} - Loss: {avg_loss:.4f}")

        model.eval()

    # =========================================================================
    # STAGE 0: SimpleMockWebShop (5 products)
    # =========================================================================
    print("\n" + "="*80)
    print("STAGE 0: SimpleMockWebShop (5 products - ULTRA SIMPLE)")
    print("="*80)

    # Initialize Stage 0 environment
    env_stage0 = SimpleMockWebShop()
    print(f"\nStage 0 - Products: 5")

    # Get expert demonstrations for Stage 0 (5 demos, one per product)
    demos_stage0 = []
    for prod_id in [1, 2, 3, 4, 5]:
        product = env_stage0.products[prod_id]
        demo = {
            'instruction': f"Find and buy {product['name']}",
            'target_product': prod_id,
            'actions': [
                f"search {product['keywords'][0]}",
                f"click {prod_id}",
                "buy now"
            ],
            'expected_rewards': [1.0, 1.0, 1.0],
            'total_reward': 3.0,
            'success': True
        }
        demos_stage0.append(demo)

    print(f"Stage 0 - Expert demos: {len(demos_stage0)}")

    # Evaluate base model on Stage 0
    print("\n" + "-"*80)
    print("Stage 0 - Base Model Evaluation")
    print("-"*80)

    base_success_s0, base_reward_s0 = evaluate(env_stage0, model, tokenizer)
    print(f"Base model - Success: {base_success_s0:.1f}%, Avg reward: {base_reward_s0:.3f}")

    # BC warm-start for Stage 0
    print("\n" + "-"*80)
    print(f"Stage 0 - BC INTENSIVE ({bc_steps_s0} steps - 2x INCREASE)")
    print("-"*80)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    bc_train(model, tokenizer, demos_stage0, optimizer, bc_steps_s0, "Stage 0")

    # Evaluate after BC
    bc_success_s0, bc_reward_s0 = evaluate(env_stage0, model, tokenizer)
    print(f"\nAfter BC - Success: {bc_success_s0:.1f}%, Avg reward: {bc_reward_s0:.3f}")
    print(f"Improvement: +{bc_success_s0 - base_success_s0:.1f}% success, +{bc_reward_s0 - base_reward_s0:.3f} reward")

    # Save Stage 0 checkpoint
    checkpoint_s0 = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'stage': 0,
        'base_success': base_success_s0,
        'base_reward': base_reward_s0,
        'bc_success': bc_success_s0,
        'bc_reward': bc_reward_s0,
    }

    print("\nSaving Stage 0 checkpoint...")
    torch.save(checkpoint_s0, '/tmp/curriculum_stage0.pt')
    print("✓ Stage 0 checkpoint saved")

    # =========================================================================
    # STAGE 1: Simple100WebShop
    # =========================================================================
    print("\n" + "="*80)
    print("STAGE 1: Simple100WebShop (100 simple products)")
    print("="*80)

    # Initialize Stage 1 environment
    env_stage1 = Simple100WebShop()
    print(f"\nStage 1 - Products: {env_stage1.num_products}")

    # Get expert demonstrations for Stage 1
    demos_stage1 = get_simple_demos(num_demos=100)
    print(f"Stage 1 - Expert demos: {len(demos_stage1)}")

    # Evaluate Stage 0 model on Stage 1 (transfer)
    print("\n" + "-"*80)
    print("Stage 1 - Stage 0 Model Evaluation (Transfer)")
    print("-"*80)

    transfer_success_s1, transfer_reward_s1 = evaluate(env_stage1, model, tokenizer)
    print(f"Stage 0 model on Stage 1 - Success: {transfer_success_s1:.1f}%, Avg reward: {transfer_reward_s1:.3f}")

    # BC warm-start for Stage 1
    print("\n" + "-"*80)
    print(f"Stage 1 - BC INTENSIVE ({bc_steps_s1} steps - 3x INCREASE)")
    print("-"*80)

    bc_train(model, tokenizer, demos_stage1, optimizer, bc_steps_s1, "Stage 1")

    # Evaluate after Stage 1 BC
    final_success_s1, final_reward_s1 = evaluate(env_stage1, model, tokenizer)
    print(f"\nAfter Stage 1 BC - Success: {final_success_s1:.1f}%, Avg reward: {final_reward_s1:.3f}")
    print(f"Improvement: +{final_success_s1 - transfer_success_s1:.1f}% success, +{final_reward_s1 - transfer_reward_s1:.3f} reward")

    # Save Stage 1 checkpoint
    checkpoint_s1 = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'stage': 1,
        'transfer_success': transfer_success_s1,
        'transfer_reward': transfer_reward_s1,
        'final_success': final_success_s1,
        'final_reward': final_reward_s1,
    }

    print("\nSaving Stage 1 checkpoint...")
    torch.save(checkpoint_s1, '/tmp/curriculum_stage1.pt')
    print("✓ Stage 1 checkpoint saved")

    # =========================================================================
    # STAGE 2: Medium200WebShop
    # =========================================================================
    print("\n" + "="*80)
    print("STAGE 2: Medium200WebShop (200 products)")
    print("="*80)

    # Initialize Stage 2 environment
    env_stage2 = Medium200WebShop()
    print(f"\nStage 2 - Products: {env_stage2.num_products}")

    # Get expert demonstrations for Stage 2
    demos_stage2 = get_medium_demos(num_demos=200)
    print(f"Stage 2 - Expert demos: {len(demos_stage2)}")

    # Evaluate Stage 1 model on Stage 2 (transfer)
    print("\n" + "-"*80)
    print("Stage 2 - Stage 1 Model Evaluation (Transfer)")
    print("-"*80)

    transfer_success_s2, transfer_reward_s2 = evaluate(env_stage2, model, tokenizer)
    print(f"Stage 1 model on Stage 2 - Success: {transfer_success_s2:.1f}%, Avg reward: {transfer_reward_s2:.3f}")

    # BC warm-start for Stage 2 - INTENSIVE TRAINING
    print("\n" + "-"*80)
    print(f"Stage 2 - BC MEGA-INTENSIVE ({bc_steps_s2} steps - 3x INCREASE from baseline 100)")
    print("-"*80)

    bc_train(model, tokenizer, demos_stage2, optimizer, bc_steps_s2, "Stage 2")

    # Evaluate after Stage 2 BC
    final_success_s2, final_reward_s2 = evaluate(env_stage2, model, tokenizer)
    print(f"\nAfter Stage 2 BC - Success: {final_success_s2:.1f}%, Avg reward: {final_reward_s2:.3f}")
    print(f"Improvement: +{final_success_s2 - transfer_success_s2:.1f}% success, +{final_reward_s2 - transfer_reward_s2:.3f} reward")

    # Save Stage 2 checkpoint
    checkpoint_s2 = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'stage': 2,
        'transfer_success': transfer_success_s2,
        'transfer_reward': transfer_reward_s2,
        'final_success': final_success_s2,
        'final_reward': final_reward_s2,
    }

    print("\nSaving Stage 2 checkpoint...")
    torch.save(checkpoint_s2, '/tmp/curriculum_stage2.pt')
    print("✓ Stage 2 checkpoint saved")

    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    print("\n" + "="*80)
    print("CURRICULUM TRAINING SUMMARY")
    print("="*80)

    summary = {
        'stage0': {
            'environment': 'SimpleMockWebShop',
            'products': 5,
            'base_success': base_success_s0,
            'base_reward': base_reward_s0,
            'bc_success': bc_success_s0,
            'bc_reward': bc_reward_s0,
            'improvement': {
                'success': bc_success_s0 - base_success_s0,
                'reward': bc_reward_s0 - base_reward_s0,
            }
        },
        'stage1': {
            'environment': 'Simple100WebShop',
            'products': 100,
            'transfer_success': transfer_success_s1,
            'transfer_reward': transfer_reward_s1,
            'final_success': final_success_s1,
            'final_reward': final_reward_s1,
            'improvement': {
                'success': final_success_s1 - transfer_success_s1,
                'reward': final_reward_s1 - transfer_reward_s1,
            }
        },
        'stage2': {
            'environment': 'Medium200WebShop',
            'products': 200,
            'transfer_success': transfer_success_s2,
            'transfer_reward': transfer_reward_s2,
            'final_success': final_success_s2,
            'final_reward': final_reward_s2,
            'improvement': {
                'success': final_success_s2 - transfer_success_s2,
                'reward': final_reward_s2 - transfer_reward_s2,
            }
        }
    }

    print("\nStage 0 (SimpleMockWebShop - 5 products):")
    print(f"  Base:  {base_success_s0:.1f}% success, {base_reward_s0:.3f} reward")
    print(f"  After BC: {bc_success_s0:.1f}% success, {bc_reward_s0:.3f} reward")
    print(f"  Improvement: +{bc_success_s0 - base_success_s0:.1f}% success, +{bc_reward_s0 - base_reward_s0:.3f} reward")

    print("\nStage 1 (Simple100WebShop):")
    print(f"  Transfer: {transfer_success_s1:.1f}% success, {transfer_reward_s1:.3f} reward")
    print(f"  After BC: {final_success_s1:.1f}% success, {final_reward_s1:.3f} reward")
    print(f"  Improvement: +{final_success_s1 - transfer_success_s1:.1f}% success, +{final_reward_s1 - transfer_reward_s1:.3f} reward")

    print("\nStage 2 (Medium200WebShop):")
    print(f"  Transfer: {transfer_success_s2:.1f}% success, {transfer_reward_s2:.3f} reward")
    print(f"  After BC: {final_success_s2:.1f}% success, {final_reward_s2:.3f} reward")
    print(f"  Improvement: +{final_success_s2 - transfer_success_s2:.1f}% success, +{final_reward_s2 - transfer_reward_s2:.3f} reward")

    # Save summary
    with open('/tmp/simple_curriculum_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n✓ Training complete!")
    print("✓ Checkpoints saved: curriculum_stage0.pt, curriculum_stage1.pt, curriculum_stage2.pt")
    print("✓ Summary saved: simple_curriculum_summary.json")

    return summary


@app.local_entrypoint()
def main():
    """Entry point for Modal."""
    import tarfile
    import io
    from pathlib import Path

    print("\n📦 Packaging code...")

    if not Path("ragen").exists():
        print("❌ Must run from week_06/ directory!")
        return

    # Create tar with code and data
    tar_buffer = io.BytesIO()
    with tarfile.open(fileobj=tar_buffer, mode='w:gz') as tar:
        tar.add('tinyzero', arcname='week_06/tinyzero')
        tar.add('ragen', arcname='week_06/ragen')
        tar.add('data', arcname='week_06/data')

    code_tar = tar_buffer.getvalue()
    print(f"✓ Code packaged ({len(code_tar)/1024:.1f} KB)")

    print("\n🚀 Starting BC-INTENSIVE 3-stage curriculum on Modal (H100 GPU)...")
    print("Stage 0: SimpleMockWebShop (5 products) - 100 BC steps (2x)")
    print("Stage 1: Simple100WebShop (100 products) - 150 BC steps (3x)")
    print("Stage 2: Medium200WebShop (200 products) - 300 BC steps (3x)")
    print("Goal: Push BC to the limit before attempting PPO")
    print("Environment: PyTorch 2.1.0 + CUDA 12.1\n")

    # Run training
    summary = train_curriculum.remote(code_tar)

    print("\n" + "="*80)
    print("TRAINING COMPLETED")
    print("="*80)
    print("\nResults summary:")
    print(summary)
