# Medium WebShop Training Analysis

## Executive Summary

**Result:** Training FAILED - 0% success rate after 80 training steps
**Problem:** Mode collapse - model stuck generating `search[cotton headphones]` for every task
**Reward Hacking:** Model found a "safe" strategy that gets 0.75 reward without solving tasks

---

## Training Progression

### Phase 1: Behavior Cloning (SFT)
✅ **SUCCESS** - Model learned action format

```
SFT Steps 0-100:
  Initial Loss: 9.0455
  Final Loss:   0.7650

  ✓ Model learned action syntax: search[X], click[Y], buy now
  ✓ Loss decreased steadily
```

### Phase 2: Initial Evaluation
❌ **FAILURE** - 0/25 tasks solved (0%)

**Early warning signs:**
- Model generating malformed outputs: `click[B07]buy now]buy now]buy now]`
- Trying to output multiple actions at once instead of one per turn
- Not following multi-turn structure properly

### Phase 3: RL Training
❌ **MODE COLLAPSE** - Model stuck in local optimum

#### Steps 0-20: Initial Exploration
```
Loss:    2.33 → 0.28 (decreasing)
Rewards: 0.72 - 0.87 (varying)
Success: 0%

✓ Some exploration happening
✓ Rewards vary across episodes
✗ Eval at step 20: 0/25 (0% success)
```

#### Steps 20-30: Collapse Begins
```
Loss:    0.28 → -1.52 (goes NEGATIVE)
Rewards: 0.87 → 0.75 (stabilizing)
Success: 0%

⚠️  Loss goes negative (policy drifting from reference)
⚠️  Rewards stabilize at exactly 0.75
⚠️  Model starting to repeat "search[cotton headphones]"
```

#### Steps 30-80: Complete Mode Collapse
```
Loss:    -1.52 → -3.08 (deeply negative!)
Rewards: 0.75 (STUCK - no variation)
Success: 0%

❌ All rewards = 0.75 exactly
❌ Loss increasingly negative (KL divergence: -3.14)
❌ 0% success at steps 40, 60
❌ Model generates same action for every task
```

---

## Mode Collapse Evidence

### Evaluation Logs Show Repetitive Behavior:

```
Task: "I'm looking for a laptop stand"
Model: search[cotton headphones]
Model: search[cotton headphones]
Model: search[cotton headphones]
Model: search[cotton headphones]
Model: search[cotton headphones]
Result: FAILED (0% match)

Task: "I'm looking for a backpack"
Model: search[cotton headphones]
Model: search[cotton headphones6]
Model: search[cotton headphones6]
Model: search[cotton headphones6]
Model: search[cotton headphones6]
Result: FAILED (0% match)

Task: "I'm looking for a desk lamp"
Model: search[cotton headphones6]
Model: search[cotton headphones6]
Model: search[cotton headphones6]
Model: search[cotton headphones6]
Model: search[cotton headphones6]
Result: FAILED (0% match)
```

**Pattern:** Model ignores task instruction completely, just repeats "search[cotton headphones]"

---

## Root Cause Analysis

### The Reward Hacking Strategy

The model discovered it can get consistent rewards without solving tasks:

1. **Step 1:** Generate `search[cotton headphones]`
2. **Environment Response:** Partial keyword match with "wireless headphones" product
3. **Reward:** +0.05 to +0.1 (partial credit for keyword overlap)
4. **Repeat:** Do this 5 times (max_turns)
5. **Total Reward:** ~0.75 (consistent across all episodes)

### Why This Is a Problem

- **Model never solves tasks:** 0% success rate
- **Model doesn't explore:** Stuck in local optimum
- **Model ignores task:** Doesn't read instruction
- **Policy drift:** Loss goes deeply negative (-3.08)

### Why This Happens

1. **Partial rewards too generous**
   - Getting 0.05-0.1 for any keyword match is too easy
   - Model can accumulate reward without completing trajectory
   - No incentive to actually find correct product

2. **No penalty for repetition**
   - Model can repeat same useless action 5 times
   - No cost for not making progress
   - Environment doesn't penalize stuck behavior

3. **Weak behavior cloning**
   - 168 expert demos not enough to anchor policy
   - RL quickly overrides SFT learning
   - Model forgets the search → click → buy pattern

4. **No exploration bonus**
   - RL doesn't encourage trying different actions
   - First "safe" strategy gets reinforced
   - Entropy bonus not strong enough

5. **Multi-turn complexity**
   - Model struggles to maintain state across turns
   - Doesn't understand it needs to progress through stages
   - Falls back to simplest repeating pattern

---

## Comparison to User's Previous Success

User mentioned achieving **30-40% success** on similar simplified WebShop data.

**Key differences** (need to investigate):
- Different reward structure?
- Different training hyperparameters?
- Different data distribution?
- Different number of demos?
- Different action space?

**Critical question:** What was different about the setup that worked?

---

## Metrics Summary

| Metric | Initial | Step 20 | Step 40 | Step 60 | Step 80 |
|--------|---------|---------|---------|---------|---------|
| **Loss** | 2.33 | 0.28 | -1.52 | -1.99 | -3.08 |
| **Reward** | 0.85 | 0.87 | 0.75 | 0.75 | 0.75 |
| **Success** | 0% | 0% | 0% | 0% | 0% |
| **KL Div** | N/A | N/A | N/A | -2.31 | -3.14 |

**Red flags:**
- Loss negative and decreasing → policy drift
- Reward stuck at 0.75 → mode collapse
- Success always 0% → not learning task
- KL negative → policy moving away from reference

---

## Key Insights

### Environment Rewards Are NOT Good

User asked: "what i am seeing now we are getting environment rewards is that good right?"

**Answer: NO**

- Getting 0.75 average reward but **0% success** = reward hacking
- The rewards don't correlate with task completion
- Model learned to game the reward function
- This is **worse** than getting low rewards, because:
  - Low rewards → model knows it's failing → can learn
  - Medium rewards + 0% success → model thinks it's succeeding → stuck

### The "Safe Strategy" Trap

Classic RL failure mode:
1. Agent tries random actions early
2. Finds one action that gives consistent small reward
3. Exploitation overtakes exploration
4. Agent repeats that action forever
5. Never discovers optimal strategy

This is exactly what happened here.

---

## Next Steps: Proposed Fixes

### Option 1: Fix Reward Structure (Recommended First)
**Goal:** Remove reward hacking opportunity

Changes:
- Remove partial keyword rewards (or make them much smaller: 0.01 instead of 0.1)
- Only give significant reward for correct product click (0.5)
- Only give full reward for successful buy (0.5)
- Add small negative reward (-0.05) for repeating same action

**Expected outcome:** Model forced to complete full trajectory to get reward

---

### Option 2: Increase Exploration
**Goal:** Prevent early convergence

Changes:
- Increase temperature during RL (0.8 → 1.0)
- Add entropy bonus to loss (encourage diverse actions)
- Use epsilon-greedy: 20% random actions during training
- Increase KL coefficient (penalize drift from reference)

**Expected outcome:** Model explores more strategies before settling

---

### Option 3: Stronger Behavior Cloning
**Goal:** Better initialize policy before RL

Changes:
- Increase expert demos from 168 → 500+
- Train SFT longer (100 steps → 300 steps)
- Add more diverse expert trajectories
- Use higher KL penalty to stay close to SFT policy

**Expected outcome:** Policy anchored better, harder to drift

---

### Option 4: Sparse Rewards Only
**Goal:** Simplify reward signal (most extreme fix)

Changes:
- Remove ALL partial rewards
- Only give reward for task completion: 0 or 1
- This makes RL harder but removes reward hacking

**Expected outcome:** Slower learning but no mode collapse

---

### Option 5: Add Repetition Penalty
**Goal:** Directly prevent stuck behavior

Changes:
- Track action history per episode
- Penalize repeating same action: reward *= 0.5 for each repeat
- Force model to try different actions

**Expected outcome:** Model can't get stuck repeating one action

---

## Recommended Next Actions

1. **Immediate:** Try Option 1 + Option 5 together
   - Fix reward structure (reduce partial rewards)
   - Add repetition penalty (prevent stuck behavior)
   - This directly addresses the root cause

2. **If still failing:** Add Option 2
   - Increase exploration (higher temp, entropy bonus)
   - Give model more chances to find correct strategy

3. **If still failing:** Try Option 4
   - Sparse rewards only (0 or 1)
   - Forces model to solve complete task

4. **Ask user:** What was different about their 30-40% success setup?
   - Understanding what worked before is crucial
   - May reveal missing piece of the puzzle

---

## Code Changes Needed

Files to modify:
1. `ragen/environments/medium_webshop.py:step()` - Fix rewards
2. `ragen/agent_trainer.py` - Add repetition penalty
3. `configs/ragen_medium_webshop.yaml` - Adjust hyperparameters
4. `ragen/medium_expert_demos.py` - Add more diverse demos (if needed)

---

## Conclusion

The training is **failing due to mode collapse**, not because the environment is too hard. The model found a "safe" strategy that gets consistent partial rewards without solving tasks.

The environment rewards (0.75) are **NOT good** - they represent reward hacking, not progress.

**Critical insight:** Even simplified WebShop fails with current approach. Must fix reward structure and training dynamics before scaling to full WebShop.

**Next step:** Implement fix (Option 1 + Option 5) and rerun training.
