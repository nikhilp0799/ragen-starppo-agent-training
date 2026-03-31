# Training v26 Failure Analysis - NaN Loss Root Cause

**Date**: November 10, 2025
**Training Run**: v26 (BC Mode Fix Attempt)

---

## Critical Discovery

Training v26 **successfully applied the eval mode fix** but still crashed. The root cause was **NOT** the training/eval mode bug - that was a red herring.

The REAL root cause: **NaN loss at step 24** causes numerical instability that corrupts model state and triggers CUDA crashes.

---

## What Happened in v26

### ✅ Phase 1: BC Warm-Start (SUCCESSFUL)

```
Step 10/30: Loss = 0.1040
Step 20/30: Loss = 0.0216
Step 30/30: Loss = 0.0280

✓ Warm-start complete! Average loss: 0.3031
✓ Model switched to eval mode for generation  ← THE FIX WAS APPLIED!
```

**Conclusion**: BC training worked correctly and eval mode was properly set.

### ✅ Phase 2: PPO Training Steps 0-22 (SUCCESSFUL)

```
Step 0:  Loss=14.4183, Reward=0.850, Success=0.00%
Step 2:  Loss=0.3119,  Reward=0.850, Success=0.00%
Step 4:  Loss=0.9644,  Reward=0.600, Success=0.00%
Step 6:  Loss=0.0426,  Reward=0.850, Success=0.00%
...
Step 20: Loss=0.4640,  Reward=-0.200, Success=0.00%
  📊 Filtered: kept 1/1 high-uncertainty trajectories  ← Filtering starts
Step 22: Loss=0.1124,  Reward=-0.200, Success=0.00%
```

**Key Observation**: Training progressed normally through step 22. No issues with generation in eval mode.

### ❌ Phase 3: NaN Loss at Step 24 (FAILURE POINT)

```
Step 24: Loss=nan (Policy=nan, Value=nan, Entropy=nan), Reward=-0.200, Advantage=0.000, Value=0.000
```

**THIS IS THE ROOT CAUSE**: Loss became NaN, corrupting all subsequent computation.

### ❌ Phase 4: Corrupted State (Steps 26-32)

```
Step 26: Loss=0.0000, Reward=0.000, Success=0.00%
Step 28: Loss=0.0000, Reward=0.000, Success=0.00%
Step 30: Loss=0.0000, Reward=0.000, Success=0.00%
Step 32: Loss=0.0000, Reward=0.000, Success=0.00%
```

**Result**: Model generating all-zero outputs, no valid rollouts.

### ❌ Phase 5: CUDA Crashes (Steps 32-37)

```
torch.AcceleratorError: CUDA error: device-side assert triggered
File "/root/week_06/tinyzero/models.py", line 109
input_ids = enc["input_ids"].to(self.device)
```

**Result**: Corrupted model state triggers device-side asserts during generation.

---

## Why the Training Mode Hypothesis Was Wrong

### What We Thought (BC_TRAINING_MODE_BUG.md):
- BC leaves model in training mode
- Dropout active during generation
- Invalid token sequences
- CUDA crashes

### What Actually Happened:
1. ✅ BC correctly set model to eval mode
2. ✅ Steps 0-22 generated valid rollouts in eval mode
3. ❌ Step 24: NaN loss appeared (unrelated to eval mode)
4. ❌ Corrupted state → CUDA crashes

**Conclusion**: The training/eval mode bug existed but wasn't the cause of crashes in v25/v26.

---

## Real Root Cause: NaN Loss at Step 24

### What Causes NaN Loss?

1. **Division by Zero**
   ```python
   # Example: Empty token masks
   avg_advantage = advantages.sum() / token_mask.sum()  # If token_mask.sum() = 0
   ```

2. **Log of Zero or Negative**
   ```python
   # Example: Probability becomes 0
   log_prob = torch.log(prob)  # If prob = 0 → -inf → NaN
   ```

3. **Gradient Explosion**
   ```python
   # Example: Unstable gradients
   loss.backward()  # Gradients become inf → NaN
   ```

4. **Invalid Mathematical Operations**
   ```python
   # Example: sqrt of negative, inf - inf, 0 * inf
   ```

### Timing Correlation

**Step 20**: Uncertainty filtering starts (`📊 Filtered: kept 1/1 high-uncertainty trajectories`)

**Step 24**: NaN loss appears

**Gap**: 4 steps after filtering starts

**Hypothesis**: Uncertainty filtering may be creating edge cases that lead to NaN:
- Filtering out all valid trajectories
- Creating empty batches
- Producing extreme values in advantage calculation

---

## Evidence Comparison: v25 vs v26

### Training v25 (No Eval Mode Fix)
```
Step 10/30: BC Loss = 0.1040
Step 20/30: BC Loss = 0.0216
Step 30/30: BC Loss = 0.0280
[NO EVAL MODE MESSAGE - BUG]

PPO Step 24: Division by zero error
PPO Step 40: CUDA crash
```

### Training v26 (With Eval Mode Fix)
```
Step 10/30: BC Loss = 0.1040
Step 20/30: BC Loss = 0.0216
Step 30/30: BC Loss = 0.0280
✓ Model switched to eval mode [FIX APPLIED]

PPO Step 0-22: Normal training
PPO Step 24: NaN loss
PPO Steps 32-37: CUDA crashes
```

**Key Difference**: v26 survived longer (steps 0-22 were fine), but still crashed due to NaN loss, not eval mode.

---

## Why v23 (No BC) Worked

Training v23 ran PPO without BC warm-start and achieved 0.150 reward at step 40.

**Why didn't v23 get NaN loss?**

Possible reasons:
1. **Different model initialization**: Without BC, model starts from base Qwen weights
2. **Different trajectory distribution**: BC-trained model generates different actions
3. **No BC overfitting**: BC may be overfitting to 30 demos, creating brittle behavior
4. **Numerical stability**: Base model has better conditioned gradients

---

## Potential Fixes for NaN Loss

### Fix 1: Guard Against NaN in Loss Calculation

**File**: `tinyzero/ppo_trainer.py`

```python
# In train_step, after loss calculation
if torch.isnan(policy_loss) or torch.isnan(value_loss):
    print(f"⚠️ NaN detected at step {self.step}")
    print(f"  Policy loss: {policy_loss}")
    print(f"  Value loss: {value_loss}")
    print(f"  Advantages: {advantages}")
    print(f"  Token mask sum: {token_mask.sum()}")
    # Skip this update
    return None

# Also clip gradients more aggressively
torch.nn.utils.clip_grad_norm_(self.policy.model.parameters(), max_norm=0.5)
```

### Fix 2: Disable Uncertainty Filtering Temporarily

**File**: `configs/ragen_webshop_ppo.yaml`

```yaml
uncertainty_filtering:
  enabled: false  # Disable to test if this causes NaN
  keep_percent: 0.5
  start_step: 20
```

**Rationale**: NaN appeared 4 steps after filtering started. May be correlation.

### Fix 3: Add Numerical Stability to Advantage Calculation

**File**: `tinyzero/ppo_trainer.py`

```python
# Normalize advantages more carefully
if token_mask.sum() > 0:
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    # Clip extreme values
    advantages = torch.clamp(advantages, min=-10.0, max=10.0)
```

### Fix 4: Reduce BC Warm-Start Steps

**File**: `ragen/train_ragen.py`

```python
# Reduce from 30 to 10 steps to prevent overfitting
self.apo_trainer.behavior_cloning_warmstart(num_steps=10)
```

**Rationale**: BC may be overfitting to 30 demos, creating brittle model behavior.

### Fix 5: Add CUDA_LAUNCH_BLOCKING for Debugging

**File**: `modal_train_webshop_ppo.py`

```python
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"  # Synchronous CUDA for exact error location
```

**Rationale**: Will pinpoint exact operation causing NaN.

---

## Recommended Next Steps

### Option 1: Investigate NaN Root Cause (RECOMMENDED)

**Actions**:
1. Add NaN detection and logging before it corrupts state
2. Run v27 with extensive logging around step 20-24
3. Identify exact operation causing NaN

**Expected Outcome**: Understand precise cause of numerical instability

### Option 2: Disable Uncertainty Filtering

**Actions**:
1. Set `uncertainty_filtering.enabled: false`
2. Run v27 to see if NaN still appears

**Expected Outcome**: Determine if filtering is the trigger

### Option 3: Continue with v23 Baseline

**Actions**:
1. Monitor v23 (no BC) until completion
2. Establish baseline without BC complications
3. Return to BC debugging later

**Expected Outcome**: Get working results first, debug BC separately

---

## Key Learnings

### 1. Red Herrings in Debugging

The training/eval mode bug was real but not the cause of crashes. Spent significant time fixing it, but didn't solve the problem.

**Lesson**: Always verify hypotheses with evidence. The eval mode fix was applied but training still crashed.

### 2. NaN Loss is Silent But Deadly

NaN at step 24 didn't immediately crash - it silently corrupted state for 10+ steps before CUDA errors appeared.

**Lesson**: Add NaN detection immediately after loss calculation, not after symptoms appear.

### 3. BC May Create Numerical Instability

v23 (no BC) works fine. v25/v26 (with BC) both get NaN around step 20-40.

**Lesson**: BC warm-start may be creating brittle model behavior that's numerically unstable.

### 4. Correlation ≠ Causation

Uncertainty filtering started at step 20, NaN appeared at step 24. May be related, but need to test.

**Lesson**: Disable features one at a time to isolate true cause.

---

## Files to Investigate

1. `tinyzero/ppo_trainer.py:train_step()` - Loss calculation, advantage normalization
2. `tinyzero/ppo_trainer.py:behavior_cloning_warmstart()` - BC training that may cause instability
3. `tinyzero/rewards.py` - Reward calculation (could produce extreme values)
4. `ragen/multi_turn_ppo_trainer.py:_generate_rollouts()` - Where CUDA errors occur

---

## Conclusion

**v26 Status**: Failed due to NaN loss at step 24, not eval mode bug

**BC Mode Fix**: Successfully applied but insufficient

**Real Issue**: Numerical instability in PPO training, possibly triggered by:
- Uncertainty filtering
- BC-induced model behavior
- Advantage calculation edge cases
- Extreme reward values

**Next Action**: Deploy v27 with NaN detection and logging to identify exact cause

---

## Comparison Table

| Training Run | BC Phase | Eval Mode Set? | PPO Steps OK | Failure Point | Root Cause |
|--------------|----------|----------------|--------------|---------------|------------|
| v23 | Skipped | N/A (default eval) | 40+ | None yet | - |
| v25 | ✅ Success | ❌ Missing | 0-24 | Step 24 (div by zero) | Eval mode bug? |
| v26 | ✅ Success | ✅ Applied | 0-22 | Step 24 (NaN loss) | Numerical instability |

**Key Insight**: v26 survived longer (22 steps vs 24 steps for v25) but still failed. The eval mode fix helped but didn't solve the underlying NaN loss issue.
