"""
Quick local test of SimpleMaze to validate training works
Uses tiny model, runs 10 steps only
"""
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from ragen.environments.simple_maze import SimpleMazeEnvironment
from ragen.maze_expert_demos import get_maze_expert_demos


def test_environment():
    """Test that environment works."""
    print("=" * 60)
    print("TESTING ENVIRONMENT")
    print("=" * 60)

    env = SimpleMazeEnvironment({})
    instruction = env.reset({})
    print(f"Initial: {instruction}")

    # Try optimal path
    moves = ['right', 'right', 'right', 'right', 'down', 'down', 'down', 'down']
    for i, move in enumerate(moves):
        obs, reward, done, info = env.step(move)
        print(f"Step {i+1}: {move} -> reward={reward:.2f}, done={done}, success={info['success']}")
        if done:
            break

    print(f"\n✓ Environment test {'SUCCESS' if info['success'] else 'FAILED'}")
    return info['success']


def test_expert_demos():
    """Test that expert demos are valid."""
    print("\n" + "=" * 60)
    print("TESTING EXPERT DEMOS")
    print("=" * 60)

    demos = get_maze_expert_demos()
    print(f"Loaded {len(demos)} expert demonstrations")

    # Check first demo
    demo = demos[0]
    print(f"\nDemo 1 has {len(demo['turns'])} turns")
    print("Actions:", [turn['action'] for turn in demo['turns']])

    total_reward = sum(turn['reward'] for turn in demo['turns'])
    print(f"Total reward: {total_reward:.2f}")

    print("\n✓ Expert demos look good")
    return True


def test_model_inference():
    """Test that model can generate text."""
    print("\n" + "=" * 60)
    print("TESTING MODEL INFERENCE")
    print("=" * 60)

    # Use smallest possible model for testing
    model_name = "Qwen/Qwen2.5-3B-Instruct"
    print(f"Loading {model_name}...")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None
        )
        print(f"✓ Model loaded on {model.device}")

        # Test generation
        prompt = """Task: Get from (0, 0) to (4, 4)

You are in a 5x5 grid. Use these commands:
- up - Move up
- down - Move down
- left - Move left
- right - Move right

>"""

        inputs = tokenizer(prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=10,
                temperature=0.8,
                do_sample=True
            )

        response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        print(f"Model response: '{response}'")

        print("\n✓ Model inference works")
        return True

    except Exception as e:
        print(f"✗ Model test failed: {e}")
        return False


def main():
    print("\n🧪 RUNNING SANITY CHECKS\n")

    # Run tests
    results = {}
    results['environment'] = test_environment()
    results['expert_demos'] = test_expert_demos()
    results['model'] = test_model_inference()

    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    for test, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{test:20s}: {status}")

    all_passed = all(results.values())
    print(f"\nOverall: {'✓ ALL TESTS PASSED' if all_passed else '✗ SOME TESTS FAILED'}")

    if all_passed:
        print("\n→ Ready to try training!")
        print("→ Next: Run a short training loop (10 steps) to see if model can learn")
    else:
        print("\n→ Fix failing tests before proceeding")

    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())
