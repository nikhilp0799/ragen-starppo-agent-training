"""
Check what the model actually sees after a search
"""
import sys
from pathlib import Path
import yaml

WEBSHOP_PATH = Path(__file__).parent.parent / "WebShop"
sys.path.insert(0, str(WEBSHOP_PATH))

from ragen.environments import WebShopEnvironment


def main():
    print("\n" + "="*60)
    print("🔍 CHECKING MODEL OBSERVATION")
    print("="*60)

    with open('configs/ragen_webshop.yaml') as f:
        config = yaml.safe_load(f)

    env = WebShopEnvironment(config)
    task = {'instruction': 'find blue wireless headphones'}

    # Reset
    state = env.reset(task)
    print("\n1. Initial State (raw):")
    print(state[:500])
    print("\n1. Initial State (rendered):")
    rendered = env.render_text(state)
    print(rendered[:500])

    # Search
    action = "search[headphones]"
    print(f"\n2. Action: {action}")
    next_state, reward, done, info = env.step(action)

    print("\n2. After Search (raw):")
    print(next_state[:800])

    print("\n2. After Search (rendered - what model sees):")
    rendered = env.render_text(next_state)
    print(rendered[:800])
    print(f"\nLength: {len(rendered)} characters")

    # Check if product IDs are visible
    import re
    product_ids = re.findall(r'(B0[A-Z0-9]{8,10})', rendered)
    print(f"\n✅ Product IDs visible in rendered text: {len(product_ids)}")
    if product_ids:
        print(f"   Products: {product_ids[:5]}")
    else:
        print(f"   ⚠️ NO PRODUCT IDs IN RENDERED TEXT!")

        # Check raw state
        raw_ids = re.findall(r'(B0[A-Z0-9]{8,10})', next_state)
        print(f"\n   But raw state has {len(raw_ids)} products: {raw_ids[:5]}")


if __name__ == "__main__":
    main()
