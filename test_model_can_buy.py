"""
Test if the model can generate click and buy actions locally
"""
import sys
from pathlib import Path
import yaml
import torch

WEBSHOP_PATH = Path(__file__).parent.parent / "WebShop"
sys.path.insert(0, str(WEBSHOP_PATH))

from ragen.environments import WebShopEnvironment
from transformers import AutoTokenizer, AutoModelForCausalLM


def test_model_can_generate_actions():
    print("\n" + "="*80)
    print("🔍 TESTING IF MODEL CAN GENERATE CLICK/BUY ACTIONS")
    print("="*80)

    # Load config
    with open('configs/ragen_webshop.yaml') as f:
        config = yaml.safe_load(f)

    # Load model (small one for CPU test)
    print("\nLoading model (Qwen 0.5B for speed)...")
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    model.eval()

    print("✓ Model loaded")

    # Create environment
    env = WebShopEnvironment(config)

    # Test 1: Can model see products after search?
    print("\n" + "-"*80)
    print("TEST 1: Search and see products")
    print("-"*80)

    task = {'instruction': 'find blue headphones'}
    state = env.reset(task)

    # Do a search
    action = "search[headphones]"
    next_state, reward, done, info = env.step(action)

    rendered = env.render_text(next_state)
    print(f"\nAfter search, model sees:")
    print(rendered[:500])

    # Check for products
    import re
    product_ids = re.findall(r'(B0[A-Z0-9]{8,10})', rendered)
    print(f"\n✅ Products visible: {len(product_ids)}")
    if product_ids:
        print(f"   First product: {product_ids[0]}")

    # Test 2: Can model generate click action?
    print("\n" + "-"*80)
    print("TEST 2: Can model generate click action?")
    print("-"*80)

    if product_ids:
        prompt = f"""You are shopping on WebShop.

Current observation:
{rendered[:800]}

Available actions:
- search[query] - search for products
- click[B0XXXXXXXX] - click on a product ID to view details
- buy now - purchase the currently viewed product

What action should you take? Just output the action, nothing else.
Action: """

        print(f"\nPrompt to model:\n{prompt[-400:]}")

        # Generate response
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=50,
                temperature=0.7,
                top_p=0.9,
                do_sample=True
            )

        response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        print(f"\nModel response: '{response.strip()}'")

        # Check if it contains click
        if 'click[' in response.lower():
            print("\n✅ Model CAN generate click actions!")
        else:
            print("\n❌ Model did NOT generate click action")
            print("   Generated something else instead")

    # Test 3: Can model generate buy action?
    print("\n" + "-"*80)
    print("TEST 3: Can model generate buy action?")
    print("-"*80)

    buy_prompt = """You are shopping on WebShop. You have found the perfect product.

Current observation:
Product: Blue Wireless Headphones
Price: $29.99
This matches your search perfectly!

Available actions:
- buy now - purchase this product
- back - go back to search

What action should you take? Just output the action, nothing else.
Action: """

    inputs = tokenizer(buy_prompt, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=20,
            temperature=0.5,
            do_sample=True
        )

    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    print(f"\nModel response: '{response.strip()}'")

    if 'buy' in response.lower():
        print("\n✅ Model CAN generate buy actions!")
    else:
        print("\n❌ Model did NOT generate buy action")

    # Test 4: What does model generate without guidance?
    print("\n" + "-"*80)
    print("TEST 4: What does untrained model naturally generate?")
    print("-"*80)

    simple_prompt = """Task: Find blue headphones

Search

Action: """

    inputs = tokenizer(simple_prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=30,
            temperature=0.5,
            do_sample=True
        )

    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    print(f"\nModel naturally generates: '{response.strip()}'")

    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print("The untrained model needs to learn the WebShop action format.")
    print("Without training or few-shot examples, it may not know to generate:")
    print("  - search[query]")
    print("  - click[B0XXXXXXXX]")
    print("  - buy now")
    print("\nThis is the EXPLORATION PROBLEM in RL training.")


if __name__ == "__main__":
    test_model_can_generate_actions()
