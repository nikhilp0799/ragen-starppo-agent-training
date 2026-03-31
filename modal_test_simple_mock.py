"""
Modal Script: Test SimpleMockWebShop with BC warm-start on GPU

This should actually work because:
1. Only 5 products
2. Simple keywords
3. Good reward shaping (+0.3 for each correct action)
4. Natural language actions accepted
"""

import modal

app = modal.App("simple-mock-webshop-test")

# Define image with all dependencies
# H100 requires PyTorch 2.1+ with CUDA 12.x for sm_90 support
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
    gpu="H100",  # H100 (80GB) for 3B model + gradients during BC training
    timeout=600,  # 10 minutes max
)
def run_simple_mock_test(code_tar: bytes):
    import torch
    import numpy as np
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import sys
    import os
    import tarfile
    import io

    # Extract code
    print("\n📦 Extracting code...", flush=True)
    tar = tarfile.open(fileobj=io.BytesIO(code_tar))
    tar.extractall("/root")
    tar.close()

    # Add to path
    sys.path.insert(0, "/root/week_06")

    # Import environment and models
    from ragen.environments.simple_webshop_mock import SimpleMockWebShop, get_expert_demonstrations
    from tinyzero.models import PolicyModel

    print("="*60)
    print("SimpleMockWebShop BC Test on GPU")
    print("="*60)

    # Setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device: {device}")

    # Load model
    print("\nLoading Qwen2.5-3B-Instruct...")
    model_name = "Qwen/Qwen2.5-3B-Instruct"

    # Create policy - PolicyModel loads the model internally
    policy = PolicyModel(model_name, device=device)

    # Get model and tokenizer from policy
    model = policy.model
    tokenizer = policy.tokenizer

    # Create environment
    env = SimpleMockWebShop()
    print(f"Environment: 5 products, simple actions")

    # Evaluation function
    def evaluate_model(num_episodes=10):
        """Test model on environment."""
        successes = 0
        total_reward_sum = 0

        for ep in range(num_episodes):
            state = env.reset()
            obs = state['observation']
            done = False
            total_reward = 0

            while not done and env.current_step < 3:
                # Generate action
                prompt = f"{obs}\nAction:"
                actions = policy.generate([prompt], max_new_tokens=10, temperature=0.7)
                action = actions[0].strip()

                # Take step
                obs, reward, done, info = env.step(action)
                total_reward += reward

            if total_reward >= 1.5:  # Got to buy successfully
                successes += 1
            total_reward_sum += total_reward

        avg_reward = total_reward_sum / num_episodes
        success_rate = successes / num_episodes
        return success_rate, avg_reward

    # Format demos for BC
    def format_demos_for_bc():
        """Format expert demos for BC warm-start."""
        demos = get_expert_demonstrations()
        training_pairs = []

        for demo in demos:
            instruction = demo['instruction']

            # Create training pairs for each action
            for i, action in enumerate(demo['actions']):
                if i == 0:
                    # First action: search
                    prompt = f"{instruction}\nWhat do you want to search for?\nAction:"
                elif i == 1:
                    # Second action: click
                    prev_action = demo['actions'][0]
                    prompt = f"{instruction}\nPrevious: {prev_action}\nSearch results shown. Which product?\nAction:"
                else:
                    # Third action: buy
                    prompt = f"{instruction}\nViewing product. What next?\nAction:"

                training_pairs.append({
                    'prompt': prompt,
                    'target_action': action
                })

        return training_pairs

    # Evaluate base model (before training)
    print("\n" + "-"*60)
    print("Evaluating BASE model (before training)...")
    base_success, base_reward = evaluate_model(num_episodes=10)
    print(f"Base model success rate: {base_success*100:.1f}%")
    print(f"Base model avg reward: {base_reward:.3f}")

    # BC warm-start
    print("\n" + "-"*60)
    print("BC Warm-Start with Expert Demonstrations...")

    # Get BC training pairs
    bc_pairs = format_demos_for_bc()
    print(f"Training pairs: {len(bc_pairs)} (5 products × 3 actions)")

    # Show sample
    print("\nSample BC training pair:")
    print(f"  Prompt: {bc_pairs[0]['prompt'][:80]}...")
    print(f"  Target: {bc_pairs[0]['target_action']}")

    # Train BC (simple supervised learning)
    print("\nTraining BC for 20 steps...")
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)

    for step in range(20):
        # Sample random batch
        batch_indices = np.random.choice(len(bc_pairs), size=min(4, len(bc_pairs)), replace=False)
        batch = [bc_pairs[i] for i in batch_indices]

        total_loss = 0
        for example in batch:
            # Tokenize
            full_text = example['prompt'] + " " + example['target_action']
            input_ids = tokenizer(full_text, return_tensors="pt").input_ids.to(device)

            # Forward pass
            outputs = model(input_ids=input_ids, labels=input_ids)
            loss = outputs.loss

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if (step + 1) % 5 == 0:
            avg_loss = total_loss / len(batch)
            print(f"  Step {step+1}/20: Loss = {avg_loss:.4f}")

    model.eval()
    print("✓ BC warm-start complete")

    # Evaluate after BC
    print("\n" + "-"*60)
    print("Evaluating AFTER BC warm-start...")
    bc_success, bc_reward = evaluate_model(num_episodes=10)
    print(f"Post-BC success rate: {bc_success*100:.1f}%")
    print(f"Post-BC avg reward: {bc_reward:.3f}")

    # Summary
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    print(f"Base model:  {base_success*100:>5.1f}% success, reward={base_reward:.3f}")
    print(f"After BC:    {bc_success*100:>5.1f}% success, reward={bc_reward:.3f}")
    improvement = (bc_success - base_success) * 100
    reward_improvement = bc_reward - base_reward
    print(f"Improvement: {improvement:>+5.1f}% success, {reward_improvement:>+.3f} reward")

    if bc_success > 0.2:
        print("\n✅ SUCCESS! Model learned something from BC!")
        print(f"   BC warm-start works on simplified environment")
    elif bc_success > base_success:
        print("\n⚠️  Small improvement, but not great yet")
    else:
        print("\n❌ No improvement - BC didn't help")

    print("\n" + "="*60)
    print("Test complete")
    print("="*60)

    return {
        "base_success": base_success,
        "base_reward": base_reward,
        "bc_success": bc_success,
        "bc_reward": bc_reward,
        "improvement_pct": improvement,
        "reward_improvement": reward_improvement,
    }


@app.local_entrypoint()
def main():
    """Run the simple mock test."""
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

    code_tar = tar_buffer.getvalue()
    print(f"✓ Code packaged ({len(code_tar)/1024:.1f} KB)")

    print("\nStarting SimpleMockWebShop BC test on Modal (GPU)...\n")

    # Run the test
    result = run_simple_mock_test.remote(code_tar)

    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    print(f"Base model:     {result['base_success']*100:.1f}% success")
    print(f"After BC:       {result['bc_success']*100:.1f}% success")
    print(f"Improvement:    {result['improvement_pct']:+.1f}%")
    print(f"Reward change:  {result['reward_improvement']:+.3f}")
    print("="*60)
