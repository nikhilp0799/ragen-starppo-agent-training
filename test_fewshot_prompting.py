"""
Test if few-shot prompting helps model generate click/buy actions
"""
import sys
from pathlib import Path
import yaml
import torch

WEBSHOP_PATH = Path(__file__).parent.parent / "WebShop"
sys.path.insert(0, str(WEBSHOP_PATH))

from ragen.environments import WebShopEnvironment
from transformers import AutoTokenizer, AutoModelForCausalLM


def test_fewshot_prompting():
    print("\n" + "="*80)
    print("🔍 TESTING FEW-SHOT PROMPTING FOR ACTION GENERATION")
    print("="*80)

    # Load model (small for CPU)
    print("\nLoading model...")
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    model.eval()

    # Create environment
    with open('configs/ragen_webshop.yaml') as f:
        config = yaml.safe_load(f)
    env = WebShopEnvironment(config)

    # Simulate search that returns products
    print("\n" + "-"*80)
    print("SIMULATION: User searched and sees products")
    print("-"*80)

    task = {'instruction': 'find blue headphones'}
    state = env.reset(task)
    action = "search[headphones]"
    next_state, reward, done, info = env.step(action)
    rendered = env.render_text(next_state)

    # Extract first product ID
    import re
    product_ids = re.findall(r'(B0[A-Z0-9]{8,10})', rendered)
    print(f"\nProducts found: {len(product_ids)}")
    if product_ids:
        print(f"First product: {product_ids[0]}")

    # Test 1: OLD PROMPT (no few-shot)
    print("\n" + "="*80)
    print("TEST 1: OLD PROMPT (no examples)")
    print("="*80)

    old_system = "You are a WebShop agent. Output ONLY valid actions: search[query], click[id], buy now, or back. NO explanations."
    old_prompt = f"""<|im_start|>system
{old_system}<|im_end|>
<|im_start|>user
{rendered[:400]}<|im_end|>
<|im_start|>assistant
"""

    inputs = tokenizer(old_prompt, return_tensors="pt", truncation=True, max_length=1024)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=30,
            temperature=0.5,
            top_p=0.9,
            do_sample=True
        )
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    print(f"\nModel output: '{response.strip()}'")

    if 'click[' in response.lower():
        print("✅ Generated click action!")
    else:
        print("❌ No click action - likely generates search or back")

    # Test 2: NEW PROMPT (with few-shot examples)
    print("\n" + "="*80)
    print("TEST 2: NEW PROMPT (with few-shot examples)")
    print("="*80)

    new_system = """You are a WebShop agent. Output ONLY valid actions in this format:

Examples of valid actions:
- search[blue wireless headphones]
- click[B08X2FSR21]
- buy now
- back

Example successful shopping session:
User: Task: find blue headphones
Assistant: search[blue headphones]
User: Page 1 (Total results: 10) [SEP] B08X2FSR21 [SEP] Blue Wireless Headphones [SEP] $29.99
Assistant: click[B08X2FSR21]
User: Product: Blue Wireless Headphones, Price: $29.99
Assistant: buy now

Output ONLY the action, nothing else. NO explanations or extra text."""

    new_prompt = f"""<|im_start|>system
{new_system}<|im_end|>
<|im_start|>user
{rendered[:400]}<|im_end|>
<|im_start|>assistant
"""

    inputs = tokenizer(new_prompt, return_tensors="pt", truncation=True, max_length=1536)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=30,
            temperature=0.5,
            top_p=0.9,
            do_sample=True
        )
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    print(f"\nModel output: '{response.strip()}'")

    if 'click[' in response.lower():
        print("✅ Generated click action!")
        if any(pid in response for pid in product_ids[:3]):
            print("✅✅ BONUS: Generated valid product ID!")
    else:
        print("❌ Still no click action")

    # Test 3: Buy action after viewing product
    print("\n" + "="*80)
    print("TEST 3: Can model generate buy after viewing product?")
    print("="*80)

    viewing_prompt = f"""<|im_start|>system
{new_system}<|im_end|>
<|im_start|>user
Task: find blue headphones

Product: Blue Wireless Bluetooth Headphones
Price: $29.99
Color: Blue
This matches your search!<|im_end|>
<|im_start|>assistant
"""

    inputs = tokenizer(viewing_prompt, return_tensors="pt", truncation=True, max_length=1536)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=20,
            temperature=0.5,
            do_sample=True
        )
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    print(f"\nModel output: '{response.strip()}'")

    if 'buy' in response.lower():
        print("✅ Generated buy action!")
    else:
        print("❌ Did not generate buy")

    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print("Few-shot prompting teaches the model:")
    print("1. Exact action format: search[query], click[B0XXX], buy now")
    print("2. When to use each action (context)")
    print("3. Complete workflow from search -> click -> buy")
    print("\nThis should dramatically improve exploration during RL training!")


if __name__ == "__main__":
    test_fewshot_prompting()
