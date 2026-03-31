"""
3-Stage Curriculum Training with BC + MultiTurnPPO for WebShop RAGEN

Uses the proper MultiTurnPPOTrainer which handles environment interaction internally!

Stage 0: SimpleMockWebShop (5 products)
  - 50 BC steps → 20 PPO episodes (reduced for faster demo)
Stage 1: Simple100WebShop (100 products)
  - 50 BC steps → 30 PPO episodes
Stage 2: Medium200WebShop (200 products)
  - 50 BC steps → 30 PPO episodes

Goal: Demonstrate RL works (even 1% improvement is success!)
"""

import modal
import sys
from pathlib import Path

# Modal setup - H100 GPU with PyTorch 2.1.0 + CUDA 12.1
app = modal.App("webshop-curriculum-multiturn-ppo")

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
    timeout=7200,  # 2 hours
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def train_curriculum_multiturn_ppo(code_tar: bytes):
    """Train 3-stage curriculum with BC warm-start + MultiTurnPPO"""
    import torch
    import tarfile
    import io
    import json
    from transformers import AutoTokenizer, AutoModelForCausalLM

    # Extract code
    tar = tarfile.open(fileobj=io.BytesIO(code_tar))
    tar.extractall("/root")
    sys.path.insert(0, "/root/week_06")

    # Import after extraction
    from ragen.environments.simple_webshop_mock import SimpleMockWebShop, get_expert_demonstrations
    from ragen.environments.simple_100_webshop import Simple100WebShop
    from ragen.environments.medium_200_webshop import Medium200WebShop
    from ragen.multi_turn_ppo_trainer import MultiTurnPPOTrainer
    from tinyzero.models import PolicyModel

    print("="*80)
    print("CURRICULUM TRAINING - 3 STAGES (BC + MultiTurnPPO)")
    print("="*80)
    print()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if torch.cuda.is_available():
        gpu_props = torch.cuda.get_device_properties(0)
        print(f"GPU: {gpu_props.name}")
        print(f"Memory: {gpu_props.total_memory / 1024**3:.2f} GB")
    print()

    # Load model and tokenizer
    model_name = "Qwen/Qwen2.5-3B-Instruct"
    print(f"Loading model: {model_name}")

    # Load as PolicyModel from the start (for PPO compatibility)
    policy_model = PolicyModel(model_name)
    tokenizer = policy_model.tokenizer  # Use the tokenizer from PolicyModel

    # Get the inner model for BC training
    model = policy_model.model
    print(f"Model loaded: {model.num_parameters() / 1e9:.2f}B parameters")
    print()

    # Training hyperparameters
    learning_rate = 1e-5
    bc_batch_size = 4

    # =========================================================================
    # BEHAVIOR CLONING FUNCTION (same as before)
    # =========================================================================
    def bc_train(model, tokenizer, demos, num_steps):
        """BC training from expert demonstrations"""
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

        # Expand demos into instruction-action pairs
        training_examples = []
        for demo in demos:
            instruction = demo['instruction']
            for action in demo['actions']:
                training_examples.append({
                    'instruction': instruction,
                    'action': action
                })

        for step in range(num_steps):
            # Sample batch
            batch_examples = [training_examples[i % len(training_examples)] for i in range(step * bc_batch_size, (step + 1) * bc_batch_size)]

            # Format prompts and actions
            prompts = []
            actions = []
            for example in batch_examples:
                instruction = example['instruction']
                action = example['action']
                prompts.append(f"Task: {instruction}\nAction:")
                actions.append(action)

            # Tokenize
            prompt_enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512)
            action_enc = tokenizer(actions, return_tensors="pt", padding=True, truncation=True, max_length=128)

            # Move to device
            prompt_ids = prompt_enc['input_ids'].to(device)
            prompt_mask = prompt_enc['attention_mask'].to(device)
            action_ids = action_enc['input_ids'].to(device)

            # Concatenate
            input_ids = torch.cat([prompt_ids, action_ids], dim=1)
            labels = input_ids.clone()
            labels[:, :prompt_ids.size(1)] = -100  # Mask prompt tokens

            # Forward pass
            outputs = model(input_ids=input_ids, labels=labels)
            loss = outputs.loss

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if (step + 1) % 10 == 0:
                avg_loss = loss.item()
                print(f"  Step {step+1}/{num_steps} - Loss: {avg_loss:.4f}")

        model.eval()

    # =========================================================================
    # PPO TRAINING FUNCTION (using MultiTurnPPOTrainer!)
    # =========================================================================
    def ppo_train(policy_model, env, num_episodes, stage_name):
        """PPO training using MultiTurnPPOTrainer

        Args:
            policy_model: PolicyModel instance (already wrapped, with BC training)
            env: WebShop environment
            num_episodes: Number of PPO episodes
            stage_name: Name of current training stage
        """
        print(f"  Initializing MultiTurnPPO trainer...")

        # Create reference model (frozen copy)
        print("Creating reference model (frozen copy)...")
        ref_model = PolicyModel(model_name)  # Fresh model from HuggingFace
        ref_model.model.eval()
        for param in ref_model.model.parameters():
            param.requires_grad = False

        # PPO config following RAGEN paper
        ppo_config = {
            'learning_rate': learning_rate,
            'ppo': {
                'ppo_epochs': 4,
                'clip_param': 0.2,
                'value_loss_coef': 0.5,
                'entropy_coef': 0.01,
                'gamma': 1.0,
                'gae_lambda': 1.0,
                'max_grad_norm': 0.5,
            },
            'environment': {
                'type': 'webshop',
                'max_turns': 10,
            }
        }

        # Initialize MultiTurnPPOTrainer - it handles environment interaction!
        ppo_trainer = MultiTurnPPOTrainer(
            policy_model=policy_model,  # Use BC-trained policy
            ref_model=ref_model,  # Fresh reference model
            config=ppo_config,
            environment=env
        )

        # Training loop - just pass task batches!
        successes = 0
        total_reward = 0.0

        for episode in range(num_episodes):
            # Create task batch (MultiTurnPPOTrainer expects this format)
            env.reset()
            task_description = env.instruction  # Use instruction attribute
            batch = [{'prompt': task_description}]

            # MultiTurnPPOTrainer handles rollout generation + optimization!
            loss, stats = ppo_trainer.train_step(batch)

            # Track stats
            episode_reward = stats.get('avg_reward', 0.0)
            if episode_reward > 1.5:  # Success threshold
                successes += 1
            total_reward += episode_reward

            if (episode + 1) % 10 == 0:
                success_rate = successes / (episode + 1) * 100
                avg_reward = total_reward / (episode + 1)
                print(f"  Episode {episode+1}/{num_episodes} - Success: {success_rate:.1f}%, Avg reward: {avg_reward:.3f}")

    # =========================================================================
    # EVALUATION FUNCTION
    # =========================================================================
    def evaluate(model, tokenizer, env, num_episodes=20):
        """Evaluate model performance"""
        model.eval()
        successes = 0
        total_reward = 0.0

        with torch.no_grad():
            for _ in range(num_episodes):
                env.reset()
                task = env.instruction  # Use instruction attribute
                done = False
                episode_reward = 0.0

                while not done:
                    obs = env.get_obs()  # Use get_obs() method
                    prompt = f"Task: {task}\nObservation: {obs}\nAction:"

                    # Generate action
                    inputs = tokenizer(prompt, return_tensors="pt").to(device)
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=50,
                        temperature=0.7,
                        do_sample=True,
                        pad_token_id=tokenizer.eos_token_id
                    )
                    action = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()

                    # Step environment
                    result = env.step(action)
                    if len(result) == 4:
                        _, reward, done, _ = result
                    else:
                        _, reward, done = result[0], result[1], result[2]

                    episode_reward += reward

                if episode_reward > 1.5:
                    successes += 1
                total_reward += episode_reward

        model.train()
        success_rate = successes / num_episodes * 100
        avg_reward = total_reward / num_episodes
        return success_rate, avg_reward

    # =========================================================================
    # STAGE 0: SimpleMockWebShop (5 products)
    # =========================================================================
    print("="*80)
    print("STAGE 0: SimpleMockWebShop (5 products)")
    print("="*80)
    print()

    env_stage0 = SimpleMockWebShop()
    demos_stage0 = get_expert_demonstrations()
    print(f"Stage 0 - Products: {len(env_stage0.products)}")
    print(f"Stage 0 - Expert demos: {len(demos_stage0)}")
    print()

    # Base model evaluation
    print("-"*80)
    print("Stage 0 - Base Model Evaluation")
    print("-"*80)
    success, reward = evaluate(model, tokenizer, env_stage0)
    print(f"Base model - Success: {success:.1f}%, Avg reward: {reward:.3f}")
    print()

    # BC training
    bc_steps_s0 = 50
    print("-"*80)
    print(f"Stage 0 - BC Training ({bc_steps_s0} steps)")
    print("-"*80)
    bc_train(model, tokenizer, demos_stage0, bc_steps_s0)
    success_bc, reward_bc = evaluate(model, tokenizer, env_stage0)
    print(f"After BC - Success: {success_bc:.1f}%, Avg reward: {reward_bc:.3f}")
    print()

    # PPO training with MultiTurnPPOTrainer!
    ppo_episodes_s0 = 20  # Reduced for faster demonstration
    print("-"*80)
    print(f"Stage 0 - MultiTurnPPO Training ({ppo_episodes_s0} episodes)")
    print("-"*80)
    ppo_train(policy_model, env_stage0, ppo_episodes_s0, "Stage 0")
    success_ppo, reward_ppo = evaluate(model, tokenizer, env_stage0)
    print(f"After PPO - Success: {success_ppo:.1f}%, Avg reward: {reward_ppo:.3f}")
    print()

    # Summary
    print("="*80)
    print("STAGE 0 SUMMARY")
    print("="*80)
    print(f"Base:     {success:.1f}% success, {reward:.3f} reward")
    print(f"After BC: {success_bc:.1f}% success, {reward_bc:.3f} reward")
    print(f"After PPO: {success_ppo:.1f}% success, {reward_ppo:.3f} reward")
    print(f"BC Improvement: {success_bc - success:+.1f}% success")
    print(f"PPO Improvement: {success_ppo - success_bc:+.1f}% success")
    print()

    # Save results
    summary = {
        'stage0': {
            'base_success': success,
            'bc_success': success_bc,
            'ppo_success': success_ppo,
            'bc_improvement': success_bc - success,
            'ppo_improvement': success_ppo - success_bc,
        }
    }

    print("✓ Training complete!")
    print(f"✓ PPO improvement over BC: {success_ppo - success_bc:+.1f}% {'🎉' if success_ppo > success_bc else ''}")

    return summary


@app.local_entrypoint()
def main():
    """Package code and run training"""
    import tarfile
    import io

    print(f"🚀 Starting BC + MultiTurnPPO curriculum on Modal (H100 GPU)...")
    print(f"Stage 0: SimpleMockWebShop (5 products) - 50 BC + 20 PPO")
    print(f"Goal: Demonstrate RL works (even 1% improvement is success!)")
    print(f"Environment: PyTorch 2.1.0 + CUDA 12.1")
    print()

    # Package code
    code_dir = Path(__file__).parent
    tar_buffer = io.BytesIO()
    with tarfile.open(fileobj=tar_buffer, mode='w:gz') as tar:
        for pattern in ['ragen', 'tinyzero']:
            for item in (code_dir / pattern).rglob('*.py'):
                arcname = str(item.relative_to(code_dir.parent))
                tar.add(item, arcname=arcname)

    code_tar = tar_buffer.getvalue()

    # Run training
    summary = train_curriculum_multiturn_ppo.remote(code_tar)

    print()
    print("Results summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
