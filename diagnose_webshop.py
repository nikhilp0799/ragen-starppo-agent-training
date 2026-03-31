"""
Diagnose WebShop Interaction
See what the environment actually returns for different actions
"""
import sys
from pathlib import Path
import yaml

# Add WebShop to path
WEBSHOP_PATH = Path(__file__).parent.parent / "WebShop"
sys.path.insert(0, str(WEBSHOP_PATH))

from ragen.environments import WebShopEnvironment


def test_search_sequence():
    """Test a complete search → click → buy sequence"""
    print("\n" + "="*60)
    print("🔍 WEBSHOP INTERACTION DIAGNOSTIC")
    print("="*60)

    with open('configs/ragen_webshop.yaml') as f:
        config = yaml.safe_load(f)

    env = WebShopEnvironment(config)

    # Test Case 1: Simple search
    print("\n" + "-"*60)
    print("TEST 1: Simple Search")
    print("-"*60)

    task = {'instruction': 'find blue wireless headphones'}
    state = env.reset(task)
    print(f"Initial state: {state[:200]}...")

    # Try a SIMPLE search
    action1 = "search[headphones]"
    print(f"\nAction: {action1}")
    next_state, reward, done, info = env.step(action1)
    print(f"Reward: {reward}")
    print(f"State: {next_state[:300]}...")

    # Check if we got product IDs
    import re
    product_ids = re.findall(r'(B0[A-Z0-9]{8,10})', next_state)
    print(f"\nFound {len(product_ids)} products: {product_ids[:5]}")

    if product_ids:
        # Try clicking first product
        action2 = f"click[{product_ids[0]}]"
        print(f"\nAction: {action2}")
        next_state, reward, done, info = env.step(action2)
        print(f"Reward: {reward}")
        print(f"State: {next_state[:300]}...")

        # Try buying
        action3 = "buy now"
        print(f"\nAction: {action3}")
        next_state, reward, done, info = env.step(action3)
        print(f"Reward: {reward}")
        print(f"Done: {done}")
        print(f"Success: {info.get('success', False)}")
    else:
        print("⚠️  NO PRODUCTS FOUND!")

    # Test Case 2: Complex search (what model generates)
    print("\n" + "-"*60)
    print("TEST 2: Complex Search (Model-style)")
    print("-"*60)

    task = {'instruction': 'find blue wireless headphones'}
    state = env.reset(task)

    # Try model's complex query
    action = "search[machine wash wash cold mens sweaters polyester cotton]"
    print(f"\nAction: {action}")
    next_state, reward, done, info = env.step(action)
    print(f"Reward: {reward}")
    product_ids = re.findall(r'(B0[A-Z0-9]{8,10})', next_state)
    print(f"Found {len(product_ids)} products: {product_ids[:5]}")
    print(f"State preview: {next_state[:300]}...")

    # Test Case 3: Very simple search
    print("\n" + "-"*60)
    print("TEST 3: Very Simple Search")
    print("-"*60)

    task = {'instruction': 'find blue wireless headphones'}
    state = env.reset(task)

    simple_searches = [
        "search[headphones]",
        "search[blue headphones]",
        "search[wireless headphones]",
        "search[products]"
    ]

    for action in simple_searches:
        state = env.reset(task)
        print(f"\nAction: {action}")
        next_state, reward, done, info = env.step(action)
        product_ids = re.findall(r'(B0[A-Z0-9]{8,10})', next_state)
        print(f"  → {len(product_ids)} products found")
        if len(product_ids) > 0:
            print(f"  → First 3: {product_ids[:3]}")


if __name__ == "__main__":
    test_search_sequence()
