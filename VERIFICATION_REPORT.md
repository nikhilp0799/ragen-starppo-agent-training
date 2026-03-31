# WebShop PPO Training Verification Report

## Date: 2025-11-09

## Summary
Comprehensive codebase review identified a **CRITICAL ISSUE** preventing effective training.

---

## ✅ Components Verified

### 1. PPO Trainer (`tinyzero/ppo_trainer.py`)
**Status: CORRECT** ✓

- Implements PPO with trained critic (value network)
- GAE with γ=1.0, λ=1.0 (RAGEN paper specs)
- Clip epsilon = 0.2
- Entropy coefficient = 0.001
- Proper advantage estimation and normalization
- Clipped surrogate objective implemented correctly

### 2. Configuration (`configs/ragen_webshop_ppo.yaml`)
**Status: CORRECT** ✓

Matches RAGEN paper specifications:
- Model: Qwen2.5-3B-Instruct
- Learning rate: 1e-5
- Rollouts: 8 prompts × 16 rollouts = 128 trajectories per step
- Max turns: 5
- PPO parameters: clip_epsilon=0.2, γ=1.0, λ=1.0
- Evaluation: 256 episodes, temperature=0.5
- Training: 100 steps

### 3. WebShop Environment (`ragen/environments/webshop.py`)
**Status: CORRECT** ✓

- Properly wraps real WebShop environment
- Handles reset() with both string and dict inputs
- Returns proper observations and rewards
- Max turns = 5 as specified

---

## 🚨 CRITICAL ISSUE FOUND

### Problem: Reward Shaping Not Applied

**Location**: `ragen/multi_turn_ppo_trainer.py` lines 99-151

**Issue**: The multi-turn trainer uses **RAW environment rewards** instead of the sophisticated **reward shaping function**.

#### Current Code (WRONG):
```python
# Line 99-148 in multi_turn_ppo_trainer.py
for turn in range(max_turns):
    # ... generate action ...
    obs, reward, done, info = self.environment.step(generated)
    episode_reward += reward  # ← RAW REWARD (usually 0.0)

rollout = {
    'prompt': initial_prompt,
    'generated_text': all_actions[-1],
    'reward': episode_reward,  # ← USING RAW REWARD
}
```

**Problem**:
- `episode_reward` is 0.0 unless the agent successfully completes the task
- Early in training, success rate is near 0%, so rewards are always 0.0
- **No learning signal = No gradient flow = No improvement**

#### Available But Unused: Dense Reward Shaping

**Location**: `tinyzero/rewards.py` function `compute_webshop_reward()`

This function provides dense rewards:
- ✅ +0.25 for relevant search queries
- ✅ +0.20 for clicking products
- ✅ +0.25 for attempting to buy
- ✅ +0.20 bonus for search→click sequence
- ✅ +0.25 bonus for click→buy sequence
- ✅ +0.20 bonus for complete sequence
- ❌ -0.15 to -0.30 penalties for invalid/wrong actions

**This function is NEVER called in the multi-turn trainer!**

---

## 📊 Impact Analysis

### Why Rewards Were Always 0.0:

1. **WebShop is Hard**: Requires 3-5 correct sequential actions:
   - `search[query]`
   - `click[product_id]`
   - `click[options]`
   - `buy now`

2. **Random Exploration**: Without expert demos, early actions are random

3. **Sparse Rewards Only**: Success probability ~0.0001% early in training

4. **No Learning Signal**: PPO cannot learn without reward variance

### Expected vs Actual:

| Scenario | Raw Reward | Should Be (Shaped) |
|----------|------------|-------------------|
| Invalid action | 0.0 | -0.15 to -0.30 |
| Valid search | 0.0 | +0.10 to +0.25 |
| Clicked product | 0.0 | +0.20 to +0.25 |
| Search→Click | 0.0 | +0.40 to +0.60 |
| Near-complete | 0.0 | +0.65 to +0.85 |
| Success | 1.0 | 1.0 |

---

## 🔧 Recommended Fix

### Option 1: Apply Reward Shaping (RECOMMENDED)

Modify `ragen/multi_turn_ppo_trainer.py` to use shaped rewards:

```python
from tinyzero.rewards import compute_webshop_reward

def _generate_rollouts(self, batch: List[Dict]) -> List[Dict]:
    rollouts = []

    for task in batch:
        instruction = task.get('instruction', task.get('prompt', ''))
        obs = self.environment.reset(instruction)

        # Track trajectory
        all_actions = []
        observations = []
        episode_reward = 0.0
        done = False

        for turn in range(max_turns):
            if done:
                break

            # Generate and execute action
            generated = self.policy.generate([current_prompt], ...)[0]
            all_actions.append(generated)
            obs, reward, done, info = self.environment.step(generated)
            observations.append(obs)
            episode_reward += reward

        # Build trajectory dict for reward shaping
        trajectory = {
            'actions': all_actions,
            'observations': observations,
            'total_reward': episode_reward
        }

        # ★ APPLY REWARD SHAPING ★
        shaped_reward = compute_webshop_reward(trajectory, task)

        rollout = {
            'prompt': initial_prompt,
            'generated_text': all_actions[-1],
            'reward': shaped_reward,  # ← USE SHAPED REWARD
            'success': episode_reward > 0.5,
            'num_turns': len(all_actions)
        }

        rollouts.append(rollout)
```

### Option 2: RAGEN Paper Approach

Check if RAGEN paper uses sparse or dense rewards. If sparse, we may need to:
1. Add expert demonstrations for warm-start
2. Use curriculum learning (start with easier tasks)
3. Increase training steps to 500-1000

---

## 📝 Additional Findings

### 1. Expert Demos Skipped (EXPECTED)
- Warning: `"⚠️ No expert demos for environment 'webshop', skipping warm-start"`
- This is correct - no expert demos exist for WebShop in codebase
- RAGEN paper trained without demos (or didn't report using them)

### 2. Instruct Model (CONFIRMED)
- Using `Qwen/Qwen2.5-3B-Instruct` ✓
- Config and logs confirm this

### 3. Training Mechanics (WORKING)
- Loss values changing: 0.0925 → 0.0141 → 0.0433 (model updating)
- PPO updates executing
- GAE advantages being computed
- **BUT: Advantages are computed from rewards that are all 0.0!**

---

## 🎯 Conclusion

The training infrastructure is **correctly implemented** but uses **sparse rewards** instead of the available **dense reward shaping**, causing zero learning signal early in training.

**Recommendation**: Apply the reward shaping fix (Option 1) before rerunning training.

---

## Next Steps

1. ✅ Verified all components
2. ⚠️ Fix reward shaping in multi_turn_ppo_trainer.py
3. 🚀 Deploy and train with shaped rewards
4. 📊 Monitor reward variance (should see non-zero rewards)
5. 🎯 Expect gradual improvement over training steps
