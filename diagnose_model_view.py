"""
Diagnose exactly what the model sees during training
"""
import sys
from pathlib import Path
import yaml
import re

WEBSHOP_PATH = Path(__file__).parent.parent / "WebShop"
sys.path.insert(0, str(WEBSHOP_PATH))

from ragen.environments import WebShopEnvironment


def main():
    print("\n" + "="*80)
    print("🔍 DIAGNOSING MODEL VIEW DURING TRAINING")
    print("="*80)

    with open('configs/ragen_webshop.yaml') as f:
        config = yaml.safe_load(f)

    env = WebShopEnvironment(config)

    # Simulate a training episode
    task = {'instruction': 'find blue wireless headphones'}

    print("\n" + "-"*80)
    print("STEP 1: Reset environment")
    print("-"*80)
    state = env.reset(task)
    print(f"\nRaw state:\n{state[:500]}\n")
    print(f"\nRendered (what model sees):\n{env.render_text(state)[:500]}\n")

    print("\n" + "-"*80)
    print("STEP 2: Execute search action")
    print("-"*80)
    action = "search[blue wireless headphones]"
    print(f"Action: {action}")
    next_state, reward, done, info = env.step(action)

    print(f"\nRaw state:\n{next_state[:800]}\n")

    rendered = env.render_text(next_state)
    print(f"\nRendered (what model sees):")
    print(rendered)
    print(f"\nLength: {len(rendered)} characters")

    # Check for product IDs
    product_ids = re.findall(r'(B0[A-Z0-9]{8,10})', rendered)
    print(f"\n{'✅' if product_ids else '❌'} Product IDs in rendered text: {len(product_ids)}")
    if product_ids:
        print(f"   Products: {product_ids[:5]}")
        print(f"\n   ✅ MODEL CAN SEE PRODUCTS!")
        print(f"   ✅ Should be able to learn: click[{product_ids[0]}]")
    else:
        print(f"   ❌ MODEL CANNOT SEE PRODUCTS!")
        print(f"   ❌ Will never learn to click!")

        # Check raw state
        raw_ids = re.findall(r'(B0[A-Z0-9]{8,10})', next_state)
        if raw_ids:
            print(f"\n   ⚠️  Raw state HAS products: {raw_ids[:5]}")
            print(f"   ⚠️  But render_text() is HIDING them!")


if __name__ == "__main__":
    main()
