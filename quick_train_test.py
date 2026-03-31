"""
Quick Training Test
Run 2-3 training steps to verify the full pipeline works
"""
import subprocess
import sys
import yaml
from pathlib import Path


def create_test_config():
    """Create minimal config for quick test"""
    config = {
        'model': {
            'name': 'Qwen/Qwen2.5-0.5B-Instruct',  # Small model for fast testing
            'ref_model': 'Qwen/Qwen2.5-0.5B-Instruct',
            'max_length': 2048,
            'sft_max_length': 512,
            'device': 'cuda' if sys.platform != 'darwin' else 'cpu',  # CPU on Mac, GPU elsewhere
        },
        'apo': {
            'beta': 0.5,
            'v_star_samples': 1,  # Just 1 for speed
            'adaptive_vstar': False,
            'learning_rate': 0.00001,
            'batch_size': 2,
            'gradient_accumulation_steps': 1,
            'kl_coef': 0.02,
            'adv_clip': 2.0,
            'clip_grad_norm': 1.0,
            'weighting_scheme': 'exp',
        },
        'sampling': {
            'temperature': 0.5,
            'top_p': 0.9,
            'top_k': 0,
            'use_min_new_tokens': False,
        },
        'training': {
            'num_epochs': 1,
            'max_steps': 3,  # Just 3 steps to verify
            'eval_every': 999,
            'save_every': 999,
        },
        'environment': {
            'type': 'webshop',
            'max_turns': 3,  # Short for fast testing
            'num_products': 100,
        },
        'data': {
            'train_size': 4,  # Minimal
            'eval_size': 2,
            'tasks': ['webshop'],
        },
        'logging': {
            'use_wandb': False,
            'log_every': 1,  # Log every step
        },
        'seed': 42,
        'uncertainty_filtering': {
            'enabled': True,
            'keep_percent': 0.50,
            'start_step': 999,  # Disable for quick test
        }
    }

    # Save config
    config_path = Path('configs/test_quick.yaml')
    config_path.parent.mkdir(exist_ok=True)
    with open(config_path, 'w') as f:
        yaml.dump(config, f)

    return config_path


def main():
    print("\n" + "="*60)
    print("🧪 QUICK TRAINING TEST")
    print("="*60)
    print("\nThis will run 3 training steps to verify:")
    print("  1. WebShop environment works")
    print("  2. Model generates actions")
    print("  3. Rewards are computed")
    print("  4. Training loop completes")
    print("\nExpected time: 2-5 minutes")
    print("="*60 + "\n")

    # Create test config
    print("📝 Creating test configuration...")
    config_path = create_test_config()
    print(f"✅ Config saved to {config_path}")

    # Run training
    print("\n🚀 Starting training test...")
    print("="*60 + "\n")

    try:
        result = subprocess.run(
            [
                sys.executable, "-u", "-m", "ragen.train_ragen",
                "--config", str(config_path),
                "--output_dir", "outputs/quick_test",
                "--skip-initial-eval",
                "--debug"
            ],
            cwd=Path.cwd(),
            timeout=600  # 10 minute timeout
        )

        print("\n" + "="*60)
        if result.returncode == 0:
            print("✅ QUICK TRAINING TEST PASSED!")
            print("\n✨ Everything is working correctly!")
            print("\nNext steps:")
            print("  1. Review outputs/quick_test/training.log")
            print("  2. Run full training: modal run modal_train_ragen.py")
            print("="*60 + "\n")
            return 0
        else:
            print("❌ TRAINING TEST FAILED")
            print(f"\nExit code: {result.returncode}")
            print("\nCheck outputs/quick_test/training.log for details")
            print("="*60 + "\n")
            return 1

    except subprocess.TimeoutExpired:
        print("\n⚠️  TEST TIMED OUT (>10 minutes)")
        print("This might indicate:")
        print("  - Model loading is slow")
        print("  - WebShop environment is hanging")
        print("  - Rollouts are taking too long")
        print("\nCheck outputs/quick_test/training.log for details")
        print("="*60 + "\n")
        return 2

    except KeyboardInterrupt:
        print("\n\n⚠️  Test interrupted by user")
        print("="*60 + "\n")
        return 3

    except Exception as e:
        print(f"\n❌ TEST CRASHED: {e}")
        import traceback
        traceback.print_exc()
        print("="*60 + "\n")
        return 4


if __name__ == "__main__":
    exit(main())
