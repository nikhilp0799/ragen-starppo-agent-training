"""
Simple BC + APO Training for WebShop RAGEN

Uses APO (Advantage-weighted Policy Optimization) instead of PPO for better stability.
Goal: Demonstrate RL works (even 1% improvement is success!)
"""

import modal
import sys
from pathlib import Path

# Modal setup
app = modal.App("webshop-curriculum-apo")

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch==2.1.0",
        index_url="https://download.pytorch.org/whl/cu121",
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
    timeout=7200,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def train_curriculum_apo(code_tar: bytes):
    """Train with BC warm-start + APO"""
    import torch
    import tarfile
    import io
    import json
    from transformers import AutoTokenizer, AutoModelForCausalLM

    # Extract code
    tar = tarfile.open(fileobj=io.BytesIO(code_tar))
    tar.extractall("/root")
    sys.path.insert(0, "/root/week_06")

    from ragen.environments.simple_webshop_mock import SimpleMockWebShop, get_expert_demonstrations
    from tinyzero.apo_trainer import APOTrainer
    import tinyzero.rewards

    # Override compute_reward for WebShop
    def compute_webshop_reward(generated_text, problem, require_cot=False):
        """
        Custom reward function for WebShop.
        Executes the generated action sequence in the environment.
        """
        env = SimpleMockWebShop()
        task = problem.get('task', '')
        target_product = problem.get('target_product', 1)

        # Initialize environment
        env.reset()

        # Set up environment with the target product
        env.target_product_id = target_product
        env.target_product = env.products[target_product]
        env.instruction = task
        env.searched = False
        env.clicked_product = None
        env.current_step = 0

        # Parse generated text for actions
        # Expected format: "search X\nclick Y\nbuy"
        actions = generated_text.strip().split('\n')

        total_reward = 0.0
        done = False

        for action in actions[:3]:  # Max 3 actions
            if done:
                break
            action = action.strip()
            if not action:
                continue

            try:
                result = env.step(action)
                if len(result) == 4:
                    _, reward, done, _ = result
                else:
                    _, reward, done = result[0], result[1], result[2]
                total_reward += reward
            except Exception:
                # Invalid action
                return 0.0

        # Return 1.0 for success, 0.0 for failure (binary for APO)
        return 1.0 if total_reward > 1.5 else 0.0

    # Monkey-patch the compute_reward function
    tinyzero.rewards.compute_reward = compute_webshop_reward

    print("="*80)
    print("BC + APO TRAINING")
    print("="*80)
    print()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if torch.cuda.is_available():
        gpu_props = torch.cuda.get_device_properties(0)
        print(f"GPU: {gpu_props.name}")
        print(f"Memory: {gpu_props.total_memory / 1024**3:.2f} GB")
    print()

    # Load model as PolicyModel for APO compatibility
    model_name = "Qwen/Qwen2.5-3B-Instruct"
    print(f"Loading model: {model_name}")

    from tinyzero.models import PolicyModel
    policy_model = PolicyModel(model_name)
    tokenizer = policy_model.tokenizer
    model = policy_model.model  # Get inner model for BC training

    print(f"Model loaded: {model.num_parameters() / 1e9:.2f}B parameters")
    print()

    # Setup
    env = SimpleMockWebShop()
    demos = get_expert_demonstrations()

    print(f"Environment: {len(env.products)} products")
    print(f"Expert demos: {len(demos)}")
    print()

    # Training params
    learning_rate = 1e-5
    bc_batch_size = 4
    bc_steps = 50
    apo_episodes = 20

    # =========================================================================
    # BEHAVIOR CLONING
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

        print(f"BC Training: {len(training_examples)} examples")

        for step in range(num_steps):
            # Sample batch
            batch_examples = [training_examples[i % len(training_examples)]
                            for i in range(step * bc_batch_size, (step + 1) * bc_batch_size)]

            # Format prompts and actions
            prompts = []
            actions = []
            for example in batch_examples:
                instruction = example['instruction']
                action = example['action']
                prompts.append(f"Task: {instruction}\\nAction:")
                actions.append(action)

            # Tokenize
            prompt_enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512)
            action_enc = tokenizer(actions, return_tensors="pt", padding=True, truncation=True, max_length=128)

            # Move to device
            prompt_ids = prompt_enc['input_ids'].to(device)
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
                print(f"  BC Step {step+1}/{num_steps} - Loss: {loss.item():.4f}")

        model.eval()
        print("BC training complete!")
        print()

    # =========================================================================
    # EVALUATION
    # =========================================================================
    def evaluate(model, tokenizer, env, num_episodes=20):
        """Evaluate model performance"""
        model.eval()
        successes = 0
        total_reward = 0.0

        with torch.no_grad():
            for _ in range(num_episodes):
                env.reset()
                task = env.instruction
                done = False
                episode_reward = 0.0

                while not done:
                    obs = env.get_obs()
                    prompt = f"Task: {task}\\nObservation: {obs}\\nAction:"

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
    # APO TRAINING
    # =========================================================================
    def apo_train(policy_model, env, num_episodes):
        """APO training - simpler and more stable than PPO"""
        print(f"APO Training: {num_episodes} episodes")

        # Create reference model (frozen copy)
        print("Creating reference model (frozen copy)...")
        from tinyzero.models import PolicyModel
        ref_model = PolicyModel(model_name)  # Fresh model from HuggingFace
        ref_model.model.eval()
        for param in ref_model.model.parameters():
            param.requires_grad = False

        # APO config
        apo_config = {
            'learning_rate': learning_rate,
            'apo': {
                'beta': 0.1,  # Advantage weight
                'gamma': 1.0,
                'gae_lambda': 1.0,
                'adaptive_vstar': True,
                'v_star_samples': 5,
            },
            'model': {
                'max_length': 128,
                'sft_max_length': 256,
                'ref_model': model_name,  # Required for V* cache
            },
            'sampling': {
                'temperature': 0.8,
                'top_p': 0.9,
                'top_k': 0,
            },
            'logging': {
                'log_every': 5,
            }
        }

        # Initialize APO trainer
        apo_trainer = APOTrainer(
            policy_model=policy_model,
            reference_model=ref_model,
            config=apo_config
        )

        successes = 0
        total_reward = 0.0

        for episode in range(num_episodes):
            env.reset()
            task = env.instruction

            # For APO, we create a batch with the task as the prompt
            # APO will generate a full response and compute reward
            # This is different from step-by-step environment interaction
            prompt = f"Task: {task}\nYou need to: 1) search for the item, 2) click on it, 3) buy it.\nGenerate the action sequence:"

            batch = [{
                'prompt': prompt,
                'task': task,
                'target_product': env.target_product_id
            }]

            # APO trainer will generate response and train
            loss, stats = apo_trainer.train_step(batch)

            # Get episode reward from stats
            episode_reward = stats.get('avg_reward', 0.0)

            if episode_reward > 0.5:  # Lower threshold for APO
                successes += 1
            total_reward += episode_reward

            if (episode + 1) % 5 == 0:
                success_rate = successes / (episode + 1) * 100
                avg_reward = total_reward / (episode + 1)
                print(f"  APO Episode {episode+1}/{num_episodes} - Success: {success_rate:.1f}%, Avg reward: {avg_reward:.3f}")

        print("APO training complete!")
        print()

    # =========================================================================
    # TRAINING PIPELINE
    # =========================================================================
    print("-"*80)
    print("Base Model Evaluation")
    print("-"*80)
    success_base, reward_base = evaluate(model, tokenizer, env)
    print(f"Base model - Success: {success_base:.1f}%, Avg reward: {reward_base:.3f}")
    print()

    print("-"*80)
    print(f"BC Training ({bc_steps} steps)")
    print("-"*80)
    bc_train(model, tokenizer, demos, bc_steps)
    success_bc, reward_bc = evaluate(model, tokenizer, env)
    print(f"After BC - Success: {success_bc:.1f}%, Avg reward: {reward_bc:.3f}")
    print()

    print("-"*80)
    print(f"APO Training ({apo_episodes} episodes)")
    print("-"*80)
    apo_train(policy_model, env, apo_episodes)
    success_apo, reward_apo = evaluate(model, tokenizer, env)
    print(f"After APO - Success: {success_apo:.1f}%, Avg reward: {reward_apo:.3f}")
    print()

    # Summary
    print("="*80)
    print("TRAINING SUMMARY")
    print("="*80)
    print(f"Base:      {success_base:.1f}% success, {reward_base:.3f} reward")
    print(f"After BC:  {success_bc:.1f}% success, {reward_bc:.3f} reward")
    print(f"After APO: {success_apo:.1f}% success, {reward_apo:.3f} reward")
    print(f"BC Improvement:  {success_bc - success_base:+.1f}%")
    print(f"APO Improvement: {success_apo - success_bc:+.1f}%")
    print()

    if success_apo > success_bc:
        print("SUCCESS! APO improved over BC baseline!")
    else:
        print("APO did not improve, but training completed successfully")

    return {
        'base_success': success_base,
        'bc_success': success_bc,
        'apo_success': success_apo,
        'bc_improvement': success_bc - success_base,
        'apo_improvement': success_apo - success_bc,
    }


@app.local_entrypoint()
def main():
    """Package code and run training"""
    import tarfile
    import io

    print("Starting BC + APO training on Modal (H100 GPU)...")
    print("Goal: Demonstrate RL works (even 1% improvement is success!)")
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
    summary = train_curriculum_apo.remote(code_tar)

    print()
    print("Results summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
