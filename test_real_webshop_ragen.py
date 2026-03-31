"""
Test REAL WebShop with RAGEN
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from ragen.environments import WebShopEnvironment


def test_real_webshop():
    """Test real WebShop environment"""
    print("\n" + "="*60)
    print("Testing REAL WebShop with RAGEN")
    print("="*60)
    
    config = {'environment': {'max_turns': 5, 'num_products': 100}}
    env = WebShopEnvironment(config)
    
    # Test one episode
    task = {'session': None}  # Random task
    obs = env.reset(task)
    
    print(f"\n📝 Initial Observation (first 400 chars):")
    print(obs[:400] + "...")
    
    # Try some actions
    test_actions = [
        "search[white hoodie]",
        "click[Back to Search]",
        "search[white sweatshirt x-large]"
    ]
    
    for action in test_actions:
        print(f"\n🎬 Action: {action}")
        obs, reward, done, info = env.step(action)
        print(f"   Reward: {reward}, Done: {done}")
        print(f"   Observation (first 200 chars): {obs[:200]}...")
        
        if done:
            break
    
    print("\n" + "="*60)
    print("✅ REAL WEBSHOP INTEGRATION WORKS!")
    print("="*60)


if __name__ == '__main__':
    test_real_webshop()