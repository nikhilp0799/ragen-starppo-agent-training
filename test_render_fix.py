"""
Test that render_text() now shows product IDs to the model
"""
import sys
from pathlib import Path
import yaml
import re

WEBSHOP_PATH = Path(__file__).parent.parent / "WebShop"
sys.path.insert(0, str(WEBSHOP_PATH))

from ragen.environments import WebShopEnvironment


def main():
    print("\n" + "="*60)
    print("🔍 TESTING RENDER_TEXT FIX")
    print("="*60)

    with open('configs/ragen_webshop.yaml') as f:
        config = yaml.safe_load(f)

    env = WebShopEnvironment(config)

    # Test with a search that finds products
    task = {'instruction': 'find products'}
    state = env.reset(task)

    # Search for products
    action = "search[products]"
    print(f"\n1. Action: {action}")
    next_state, reward, done, info = env.step(action)

    print(f"\n2. Raw state (first 400 chars):")
    print(next_state[:400])

    print(f"\n3. Rendered text (what model sees) - first 600 chars:")
    rendered = env.render_text(next_state)
    print(rendered[:600])

    # Check if product IDs are visible in rendered text
    product_ids = re.findall(r'(B0[A-Z0-9]{8,10})', rendered)

    print(f"\n4. Product IDs visible in rendered text: {len(product_ids)}")
    if product_ids:
        print(f"   ✅ SUCCESS! Products: {product_ids[:5]}")
        print(f"\n   Model can now see products and learn to click them!")
    else:
        print(f"   ❌ FAILED! No product IDs visible")
        print(f"   But raw state has products - render_text() still broken")


if __name__ == "__main__":
    main()
