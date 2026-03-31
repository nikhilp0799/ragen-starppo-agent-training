"""
3-Stage Curriculum Training with BC + PPO for WebShop RAGEN

Now that we know BC works (10% success), add PPO on top!

Stage 0: SimpleMockWebShop (5 products)
  - 50 BC steps → 50 PPO episodes
Stage 1: Simple100WebShop (100 products)
  - 50 BC steps → 100 PPO episodes
Stage 2: Medium200WebShop (200 products)
  - 100 BC steps → 200 PPO episodes

PPO steps scale with task complexity, just like BC!
"""

import modal
import sys
from pathlib import Path

# Modal setup - H100 GPU with PyTorch 2.1.0 + CUDA 12.1
app = modal.App("webshop-curriculum-bc-ppo")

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
    timeout=7200,  # 2 hour timeout for BC + PPO
)
def train_curriculum_bc_ppo(code_tar: bytes):
    """Run 3-stage curriculum training with BC + PPO."""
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
    from tinyzero.ppo_trainer import PPOTrainer

    print("="*80)
    print("CURRICULUM TRAINING - 3 STAGES (BC + PPO)")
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

    # Training hyperparameters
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

    # Model wrapper class for PPO trainer
    class ModelWrapper:
        """Wrapper to make model compatible with PPOTrainer."""
        def __init__(self, model, tokenizer):
            self.model = model
            self.tokenizer = tokenizer

        def parameters(self):
            """Delegate to model's parameters for optimizer."""
            return self.model.parameters()

    def ppo_train(policy_model, reference_model, tokenizer, env, num_episodes, stage_name):
        """PPO training for exploration and improvement."""
        print(f"  Initializing PPO trainer...")

        # Wrap models for PPO trainer compatibility
        policy_wrapped = ModelWrapper(policy_model, tokenizer)
        reference_wrapped = ModelWrapper(reference_model, tokenizer)

        # PPO config following RAGEN paper
        ppo_config = {
            'learning_rate': learning_rate,
            'ppo_epochs': 4,
            'clip_param': 0.2,
            'value_loss_coef': 0.5,
            'entropy_coef': 0.01,
            'gamma': 1.0,  # Discount factor
            'gae_lambda': 1.0,  # GAE parameter
            'max_grad_norm': 0.5,
        }

        ppo_trainer = PPOTrainer(
            policy_model=policy_wrapped,
            reference_model=reference_wrapped,
            config=ppo_config
        )

        successes = 0
        total_reward = 0.0

        for episode in range(num_episodes):
            obs = env.reset()
            done = False
            episode_reward = 0.0

            instruction = obs.get('instruction', obs)
            observation = obs.get('observation', obs) if isinstance(obs, dict) else obs

            # Collect trajectory
            trajectory = {
                'states': [],
                'actions': [],
                'rewards': [],
                'dones': [],
            }

            step = 0
            while not done and step < 3:
                # Create prompt
                prompt = f"{instruction}\n{observation}\nAction:"

                # Tokenize for model
                inputs = tokenizer(
                    prompt,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512
                ).to(policy_model.device)

                # Generate action
                with torch.no_grad():
                    outputs = policy_model.generate(
                        **inputs,
                        max_new_tokens=50,
                        do_sample=True,
                        temperature=0.7,
                        pad_token_id=tokenizer.pad_token_id,
                        output_scores=True,
                        return_dict_in_generate=True,
                    )

                # Decode action
                action_text = tokenizer.decode(
                    outputs.sequences[0][inputs['input_ids'].shape[1]:],
                    skip_special_tokens=True
                ).strip()

                # Store trajectory
                trajectory['states'].append(prompt)
                trajectory['actions'].append(action_text)

                # Take step in environment
                result = env.step(action_text)
                if len(result) == 4:
                    obs, reward, done, info = result
                else:
                    obs, reward, done = result[0], result[1], result[2]

                observation = obs if not isinstance(obs, dict) else obs.get('observation', obs)
                trajectory['rewards'].append(reward)
                trajectory['dones'].append(done)
                episode_reward += reward
                step += 1

            # Update policy with collected trajectory
            ppo_trainer.train_step(
                states=trajectory['states'],
                actions=trajectory['actions'],
                rewards=trajectory['rewards'],
                tokenizer=tokenizer,
            )

            if episode_reward > 1.5:
                successes += 1
            total_reward += episode_reward

            if (episode + 1) % 10 == 0:
                success_rate = successes / (episode + 1) * 100
                avg_reward = total_reward / (episode + 1)
                print(f"  Episode {episode+1}/{num_episodes} - Success: {success_rate:.1f}%, Avg reward: {avg_reward:.3f}")

    # =========================================================================
    # STAGE 0: SimpleMockWebShop (5 products)
    # =========================================================================
    print("\n" + "="*80)
    print("STAGE 0: SimpleMockWebShop (5 products)")
    print("="*80)

    env_stage0 = SimpleMockWebShop()
    print(f"\nStage 0 - Products: 5")

    # Expert demonstrations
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
        }
        demos_stage0.append(demo)

    print(f"Stage 0 - Expert demos: {len(demos_stage0)}")

    # Base evaluation
    print("\n" + "-"*80)
    print("Stage 0 - Base Model Evaluation")
    print("-"*80)
    base_success_s0, base_reward_s0 = evaluate(env_stage0, model, tokenizer)
    print(f"Base model - Success: {base_success_s0:.1f}%, Avg reward: {base_reward_s0:.3f}")

    # BC training
    bc_steps_s0 = 50
    print("\n" + "-"*80)
    print(f"Stage 0 - BC Training ({bc_steps_s0} steps)")
    print("-"*80)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    bc_train(model, tokenizer, demos_stage0, optimizer, bc_steps_s0, "Stage 0")

    # Evaluate after BC
    bc_success_s0, bc_reward_s0 = evaluate(env_stage0, model, tokenizer)
    print(f"After BC - Success: {bc_success_s0:.1f}%, Avg reward: {bc_reward_s0:.3f}")

    # PPO training
    ppo_episodes_s0 = 30  # REDUCED for faster demonstration
    print("\n" + "-"*80)
    print(f"Stage 0 - PPO Training ({ppo_episodes_s0} episodes)")
    print("-"*80)

    # Create reference model (frozen copy of BC-trained model)
    print("Creating reference model (frozen copy)...")
    reference_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    reference_model.load_state_dict(model.state_dict())
    reference_model.eval()
    for param in reference_model.parameters():
        param.requires_grad = False

    ppo_train(model, reference_model, tokenizer, env_stage0, ppo_episodes_s0, "Stage 0")

    # Final evaluation
    final_success_s0, final_reward_s0 = evaluate(env_stage0, model, tokenizer)
    print(f"\nAfter PPO - Success: {final_success_s0:.1f}%, Avg reward: {final_reward_s0:.3f}")
    print(f"Total improvement: +{final_success_s0 - base_success_s0:.1f}% success")

    # Save Stage 0 checkpoint
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'stage': 0,
    }, '/tmp/curriculum_bc_ppo_stage0.pt')
    print("✓ Stage 0 checkpoint saved")

    # =========================================================================
    # STAGE 1: Simple100WebShop
    # =========================================================================
    print("\n" + "="*80)
    print("STAGE 1: Simple100WebShop (100 products)")
    print("="*80)

    env_stage1 = Simple100WebShop()
    demos_stage1 = get_simple_demos(num_demos=100)
    print(f"\nStage 1 - Products: {env_stage1.num_products}")
    print(f"Stage 1 - Expert demos: {len(demos_stage1)}")

    # Transfer evaluation
    print("\n" + "-"*80)
    print("Stage 1 - Transfer Evaluation")
    print("-"*80)
    transfer_success_s1, transfer_reward_s1 = evaluate(env_stage1, model, tokenizer)
    print(f"Transfer - Success: {transfer_success_s1:.1f}%, Avg reward: {transfer_reward_s1:.3f}")

    # BC training
    bc_steps_s1 = 50
    print("\n" + "-"*80)
    print(f"Stage 1 - BC Training ({bc_steps_s1} steps)")
    print("-"*80)
    bc_train(model, tokenizer, demos_stage1, optimizer, bc_steps_s1, "Stage 1")

    bc_success_s1, bc_reward_s1 = evaluate(env_stage1, model, tokenizer)
    print(f"After BC - Success: {bc_success_s1:.1f}%, Avg reward: {bc_reward_s1:.3f}")

    # PPO training (more episodes for harder task)
    ppo_episodes_s1 = 50  # REDUCED for faster demonstration
    print("\n" + "-"*80)
    print(f"Stage 1 - PPO Training ({ppo_episodes_s1} episodes)")
    print("-"*80)

    # Update reference model to current BC-trained state
    print("Updating reference model...")
    reference_model.load_state_dict(model.state_dict())

    ppo_train(model, reference_model, tokenizer, env_stage1, ppo_episodes_s1, "Stage 1")

    final_success_s1, final_reward_s1 = evaluate(env_stage1, model, tokenizer)
    print(f"\nAfter PPO - Success: {final_success_s1:.1f}%, Avg reward: {final_reward_s1:.3f}")
    print(f"Total improvement: +{final_success_s1 - transfer_success_s1:.1f}% success")

    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'stage': 1,
    }, '/tmp/curriculum_bc_ppo_stage1.pt')
    print("✓ Stage 1 checkpoint saved")

    # =========================================================================
    # STAGE 2: Medium200WebShop
    # =========================================================================
    print("\n" + "="*80)
    print("STAGE 2: Medium200WebShop (200 products)")
    print("="*80)

    env_stage2 = Medium200WebShop()
    demos_stage2 = get_medium_demos(num_demos=200)
    print(f"\nStage 2 - Products: {env_stage2.num_products}")
    print(f"Stage 2 - Expert demos: {len(demos_stage2)}")

    # Transfer evaluation
    print("\n" + "-"*80)
    print("Stage 2 - Transfer Evaluation")
    print("-"*80)
    transfer_success_s2, transfer_reward_s2 = evaluate(env_stage2, model, tokenizer)
    print(f"Transfer - Success: {transfer_success_s2:.1f}%, Avg reward: {transfer_reward_s2:.3f}")

    # BC training (doubled for harder task)
    bc_steps_s2 = 50  # REDUCED for faster demonstration
    print("\n" + "-"*80)
    print(f"Stage 2 - BC Training ({bc_steps_s2} steps - DOUBLED)")
    print("-"*80)
    bc_train(model, tokenizer, demos_stage2, optimizer, bc_steps_s2, "Stage 2")

    bc_success_s2, bc_reward_s2 = evaluate(env_stage2, model, tokenizer)
    print(f"After BC - Success: {bc_success_s2:.1f}%, Avg reward: {bc_reward_s2:.3f}")

    # PPO training (doubled for hardest task)
    ppo_episodes_s2 = 50  # REDUCED for faster demonstration
    print("\n" + "-"*80)
    print(f"Stage 2 - PPO Training ({ppo_episodes_s2} episodes - DOUBLED)")
    print("-"*80)

    # Update reference model to current BC-trained state
    print("Updating reference model...")
    reference_model.load_state_dict(model.state_dict())

    ppo_train(model, reference_model, tokenizer, env_stage2, ppo_episodes_s2, "Stage 2")

    final_success_s2, final_reward_s2 = evaluate(env_stage2, model, tokenizer)
    print(f"\nAfter PPO - Success: {final_success_s2:.1f}%, Avg reward: {final_reward_s2:.3f}")
    print(f"Total improvement: +{final_success_s2 - transfer_success_s2:.1f}% success")

    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'stage': 2,
    }, '/tmp/curriculum_bc_ppo_stage2.pt')
    print("✓ Stage 2 checkpoint saved")

    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    print("\n" + "="*80)
    print("CURRICULUM TRAINING SUMMARY (BC + PPO)")
    print("="*80)

    summary = {
        'stage0': {
            'environment': 'SimpleMockWebShop',
            'products': 5,
            'base_success': base_success_s0,
            'bc_success': bc_success_s0,
            'final_success': final_success_s0,
        },
        'stage1': {
            'environment': 'Simple100WebShop',
            'products': 100,
            'transfer_success': transfer_success_s1,
            'bc_success': bc_success_s1,
            'final_success': final_success_s1,
        },
        'stage2': {
            'environment': 'Medium200WebShop',
            'products': 200,
            'transfer_success': transfer_success_s2,
            'bc_success': bc_success_s2,
            'final_success': final_success_s2,
        }
    }

    print("\nStage 0 (5 products):")
    print(f"  Base: {base_success_s0:.1f}% → BC: {bc_success_s0:.1f}% → PPO: {final_success_s0:.1f}%")

    print("\nStage 1 (100 products):")
    print(f"  Transfer: {transfer_success_s1:.1f}% → BC: {bc_success_s1:.1f}% → PPO: {final_success_s1:.1f}%")

    print("\nStage 2 (200 products):")
    print(f"  Transfer: {transfer_success_s2:.1f}% → BC: {bc_success_s2:.1f}% → PPO: {final_success_s2:.1f}%")

    with open('/tmp/curriculum_bc_ppo_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n✓ Training complete!")
    print("✓ Checkpoints saved for all stages")
    print("✓ Summary saved: curriculum_bc_ppo_summary.json")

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

    print("\nStarting 3-stage curriculum training (BC + PPO) on Modal (H100 GPU)...")
    print("Stage 0: 5 products - 50 BC + 50 PPO")
    print("Stage 1: 100 products - 50 BC + 100 PPO")
    print("Stage 2: 200 products - 100 BC + 200 PPO")
    print("Environment: PyTorch 2.1.0 + CUDA 12.1\n")

    # Run training
    summary = train_curriculum_bc_ppo.remote(code_tar)

    print("\n" + "="*80)
    print("TRAINING COMPLETED")
    print("="*80)
    print("\nResults summary:")
    print(summary)
