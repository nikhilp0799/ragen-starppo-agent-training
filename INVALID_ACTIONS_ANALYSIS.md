# Analysis: Why Model Generates Invalid Actions

## Date: 2025-11-09

## 🔍 Investigation Results

### Observed Behavior

During evaluation, the model generates **garbage outputs** instead of valid WebShop actions:

```
Expected: search[blue headphones]
Actual:   Task Task TaskD?？?？？？？B？？？？？？？？？？？？？？？？？？？？

Expected: click[B08X2FSR21]
Actual:   Task Task TaskD?B? Task? Search? ? ? ?D?B? ? ? ?D?B? ? ? ?D?B?

Expected: buy now
Actual:   Task Task TaskD? Task? TaskD? E? E?\nA\nB\nB\nC\nC\nC\nD\nD\nE
```

### ❌ ROOT CAUSE IDENTIFIED

**Location**: `ragen/multi_turn_ppo_trainer.py` lines 96-122

**Problem**: The PPO trainer generates actions **WITHOUT a system prompt** that explains the action format!

#### Current Code (BROKEN):
```python
# Line 97-98: Build prompt
initial_prompt = f"Task: {instruction}\n\nWhat should you do?"
current_prompt = initial_prompt

# Line 112-122: Generate WITHOUT system prompt
generated = self.policy.generate(
    [current_prompt],  # ← Just the task, NO format instructions!
    max_length=512,
    temperature=0.9,
    ...
)[0]
```

**What the model sees**:
```
Task: find blue wireless headphones

What should you do?
```

**What the model needs to see**:
```
<|im_start|>system
You are a WebShop agent. Output ONLY valid actions:
- search[query]
- click[B0XXXXXXXX]
- buy now
- back

Examples:
search[blue headphones]
click[B08X2FSR21]
buy now
<|im_end|>
<|im_start|>user
Task: find blue wireless headphones

What should you do?
<|im_end|>
<|im_start|>assistant
```

### 🔎 Comparison with Working Code

The `agent_trainer.py` (used in other experiments) **DOES use system prompts**:

**File**: `ragen/agent_trainer.py` lines 318-346

```python
# ✓ CORRECT: Includes system prompt with examples
system_prompt = """You are a WebShop agent. Your goal is to find and buy the right product.

VALID ACTIONS:
1. search[query] - search for products
2. click[B0XXXXXXXX] - click a product ID (MUST start with B0)
3. buy now - purchase the current product
4. back - go back to search

IMPORTANT: When you see product IDs like "B08X2FSR21 [SEP] Product Name [SEP] $29.99",
extract ONLY the product ID (B08X2FSR21) for clicking.

EXAMPLES:
User: Task: find blue headphones
Assistant: search[blue headphones]

User: Results: B08X2FSR21 [SEP] Sony WH-1000XM4 [SEP] $349.99
Assistant: click[B08X2FSR21]

User: Product page for Sony WH-1000XM4
Assistant: buy now
"""

# Combine system prompt + observation
full_prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{obs_text}<|im_end|>\n<|im_start|>assistant\n"

generated = self.policy.generate([full_prompt], **gen_kwargs)
```

---

## 📊 Impact Analysis

### Why This Breaks Training

1. **No Format Knowledge**: Model has no idea it should output `search[...]` format
2. **Random Token Generation**: Without constraints, model outputs random tokens that satisfy loss function
3. **No Learning Signal**: Even with reward shaping, the model can't learn the format from scratch in 100 steps
4. **Instruct Model Confusion**: Qwen2.5-3B-Instruct is trained to be chatty and helpful, not terse action-only

### Why Loss Decreased But Success Stayed at 0%

- **Loss Metric**: Measures how well model predicts SOME tokens (even garbage ones)
- **Loss Decreased**: Model learned to reduce uncertainty in its token predictions
- **But**: It learned to confidently predict garbage, not valid actions
- **Success = 0%**: WebShop environment rejects all invalid action formats

---

## ✅ Solution Strategy

### 1. Add System Prompts to PPO Trainer (CRITICAL)

**File to modify**: `ragen/multi_turn_ppo_trainer.py`

**Changes needed**:
```python
def _generate_rollouts(self, batch: List[Dict]) -> List[Dict]:
    # Add system prompt
    system_prompt = """You are a WebShop agent. Output ONLY valid actions:
    - search[query] - search for products
    - click[B0XXXXXXXX] - click a product ID
    - buy now - purchase current product
    - back - go back

    RULES:
    1. Output ONLY the action, nothing else
    2. No explanations, no reasoning
    3. Product IDs MUST start with B0 or B1

    Examples:
    search[blue wireless headphones]
    click[B08X2FSR21]
    buy now
    """

    for task in batch:
        instruction = task.get('instruction', '')
        obs = self.environment.reset(instruction)

        # Build prompt WITH system prompt
        obs_text = self.environment.render_text(obs)
        full_prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{obs_text}<|im_end|>\n<|im_start|>assistant\n"

        generated = self.policy.generate([full_prompt], ...)
```

### 2. Expert Demonstrations for Bootstrap Learning

Create `ragen/webshop_expert_demos.py` with ~20 expert trajectories showing correct action sequences.

**Benefits**:
- Teaches model the format before RL training
- Provides strong supervision signal
- RAGEN paper likely used this approach

### 3. Curriculum Learning

Enable easier tasks first:
- Start with simple 1-attribute tasks (color only)
- Progress to 2-attribute tasks (color + size)
- Finally train on full 3-attribute tasks

**Benefits**:
- Model learns format on easy tasks first
- Gradually increases complexity
- Prevents early failure discouragement

---

## 📈 Expected Improvements

### With System Prompts Only
- **Format accuracy**: 0% → 60-80%
- **Valid actions**: Model will start outputting `search[...]` instead of garbage
- **Success rate**: Still low (5-10%) because format ≠ correct reasoning

### With System Prompts + Expert Demos
- **Format accuracy**: 80-95%
- **Success rate**: 10-25% after 100 steps
- **Success rate**: 30-50% after 500 steps

### With All Three (Prompts + Demos + Curriculum)
- **Format accuracy**: 95-99%
- **Success rate**: 15-30% after 100 steps
- **Success rate**: 40-60% after 500 steps (matching RAGEN paper)

---

## 🎯 Implementation Priority

1. **HIGH PRIORITY**: Add system prompts to PPO trainer ← DO THIS FIRST
2. **HIGH PRIORITY**: Create expert demonstrations ← Essential for bootstrapping
3. **MEDIUM PRIORITY**: Enable curriculum learning ← Nice to have
4. **LOW PRIORITY**: Increase training steps to 500-1000 ← After above fixes

---

## 🔧 Next Steps

1. Fix multi_turn_ppo_trainer.py to include system prompts
2. Create webshop_expert_demos.py with 20-30 example trajectories
3. Update config to enable curriculum learning
4. Re-run training with all fixes
5. Expect to see valid actions and gradual success rate improvement
