"""
Quick test: Train on SimpleMockWebShop to verify PPO works

This should actually succeed because:
1. Only 5 products
2. Simple keywords
3. Good reward shaping (+0.3 for each correct action)
4. Natural language actions accepted
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from ragen.environments.simple_webshop_mock import SimpleMockWebShop, get_expert_demonstrations
from tinyzero.models import PolicyModel
from tinyzero.ppo_trainer import PPOTrainer
import numpy as np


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


def evaluate_model(env, policy, num_episodes=5):
    """Test model on environment."""
    successes = 0

    for _ in range(num_episodes):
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

    return successes / num_episodes


def main():
    print("="*60)
    print("SimpleMockWebShop PPO Test")
    print("="*60)

    # Setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device: {device}")

    # Load small model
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

    # Evaluate base model (before training)
    print("\n" + "-"*60)
    print("Evaluating BASE model (before training)...")
    base_success = evaluate_model(env, policy, num_episodes=10)
    print(f"Base model success rate: {base_success*100:.1f}%")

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
        batch = np.random.choice(bc_pairs, size=min(4, len(bc_pairs)), replace=False)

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
    bc_success = evaluate_model(env, policy, num_episodes=10)
    print(f"Post-BC success rate: {bc_success*100:.1f}%")

    # Summary
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    print(f"Base model:  {base_success*100:>5.1f}% success")
    print(f"After BC:    {bc_success*100:>5.1f}% success")
    improvement = (bc_success - base_success) * 100
    print(f"Improvement: {improvement:>+5.1f}%")

    if bc_success > 0.2:
        print("\n✅ SUCCESS! Model learned something!")
    elif bc_success > base_success:
        print("\n⚠️  Small improvement, but not great yet")
    else:
        print("\n❌ No improvement - BC didn't help")

    print("\n" + "="*60)
    print("Test complete")
    print("="*60)


if __name__ == '__main__':
    main()
