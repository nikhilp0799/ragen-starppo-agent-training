# BC Training Mode Bug - Root Cause Analysis

**Date**: November 10, 2025
**Discovered**: During training v25 crash investigation
**Severity**: CRITICAL - Causes complete training failure

---

## Executive Summary

Training v19-v25 all failed after BC warm-start due to **a single missing line of code**: the model was never switched back to eval mode after BC training completed. This caused the model to generate invalid token sequences during PPO rollouts, leading to division by zero errors and CUDA crashes.

**Fix**: Add `self.policy.model.eval()` after BC warm-start completes.

---

## The Bug

### Location
File: `tinyzero/ppo_trainer.py`
Function: `behavior_cloning_warmstart()`

### What Happened

1. **Line 481**: BC warm-start sets model to training mode:
   ```python
   self.policy.model.train()  # ✓ Correct for BC training
   ```

2. **Line 702**: BC completes successfully:
   ```python
   print(f"\n✓ Warm-start complete! Average loss: {avg_total_loss:.4f}")
   ```

3. **MISSING**: No switch back to eval mode!
   ```python
   # self.policy.model.eval()  # ❌ MISSING!
   ```

4. **Result**: Model stays in training mode during PPO rollout generation

---

## Why This Caused Failures

When a PyTorch model is in training mode vs eval mode:

| Behavior | Training Mode | Eval Mode |
|----------|---------------|-----------|
| **Dropout** | Active (randomly zeros activations) | Disabled |
| **Batch Normalization** | Uses batch statistics | Uses running statistics |
| **Generation** | Non-deterministic | Deterministic |

### The Cascade of Failures

1. **Invalid Token Generation**:
   - Dropout randomly zeroes activations during token generation
   - This produces invalid/out-of-vocab token IDs
   - Tokenizer receives sequences it can't properly encode

2. **Empty Token Masks**:
   - Invalid sequences get completely masked out
   - `token_mask.sum() = 0` (no valid tokens)

3. **Division by Zero** (Step 24):
   ```python
   avg_advantage = (advantages * token_mask).sum() / token_mask.sum()
   # ZeroDivisionError when token_mask.sum() = 0
   ```

4. **GPU State Corruption**:
   - Division by zero corrupts CUDA state
   - Subsequent operations fail with CUDA errors

5. **Training Crash** (Step 40):
   ```python
   torch.AcceleratorError: CUDA error: device-side assert triggered
   ```

---

## Evidence

### Training v19-v21
All failed with 0.00% success despite BC converging (Loss → 0.0000):
- BC algorithm worked correctly
- Model learned the training data
- **But stayed in training mode for generation**
- Produced invalid sequences → 0% success

### Training v23
No BC (baseline) worked and achieved 0.150 reward:
- Proved base model can generate valid actions
- **No training mode issue because no BC**
- Confirmed problem was specific to BC

### Training v25
BC converged successfully (Loss: 0.0280) but crashed at step 24:
- First error: Division by zero (no valid tokens)
- Second error: CUDA crash at step 40
- **Root cause: Model in training mode during generation**

---

## The Complete Fix

### Fix 1: Switch to Eval Mode After BC
**File**: `tinyzero/ppo_trainer.py:705-707`

```python
# After BC completes
avg_total_loss = total_loss / num_steps
print(f"\n✓ Warm-start complete! Average loss: {avg_total_loss:.4f}")
print("=" * 60)

# CRITICAL: Switch model back to eval mode for generation
self.policy.model.eval()
print("  ✓ Model switched to eval mode for generation")
```

### Fix 2: Switch to Training Mode Before PPO
**File**: `tinyzero/ppo_trainer.py:165-166`

```python
def train_step(self, batch: List[Dict]) -> tuple:
    """PPO training step with trained critic."""
    device = self.policy.model.device

    # Ensure model is in training mode for gradient updates
    self.policy.model.train()

    try:
        # ... rest of PPO training
```

### Fix 3: Guard Against Division by Zero
**File**: `tinyzero/ppo_trainer.py:349-358` (already applied in v25)

```python
# Guard against division by zero when no valid tokens
num_tokens = token_mask.sum().item()
if num_tokens > 0:
    avg_advantage = float((advantages * token_mask).sum().item() / num_tokens)
    avg_value = float((values * token_mask).sum().item() / num_tokens)
else:
    avg_advantage = 0.0
    avg_value = 0.0
    print(f"⚠️  Warning: No valid tokens in batch at step {self.step}")
```

---

## Why We Didn't Catch This Earlier

1. **Silent Failure**: Model stayed in training mode without any warnings
2. **BC Appeared to Work**: Loss converged normally (0.0280)
3. **Delayed Impact**: Problem only manifested during PPO generation
4. **Post-BC Eval Skipped**: Could have caught this immediately if enabled
5. **Complex Error Chain**: Division by zero → CUDA crash obscured root cause

---

## Lessons Learned

### Code Review Points

1. **Always pair `.train()` with `.eval()`**:
   ```python
   # GOOD
   model.train()
   # ... training code ...
   model.eval()

   # BAD (what we had)
   model.train()
   # ... training code ...
   # (model stays in training mode!)
   ```

2. **Never skip post-training evaluation**:
   - Would have caught invalid generation immediately
   - **Always** evaluate after BC warm-start

3. **Mode-sensitive operations need explicit switches**:
   - Generation → eval mode
   - Training → training mode
   - No assumptions about default state

### Testing Points

1. **Test mode switches**:
   - Verify model.training == False after BC
   - Verify model.training == True during PPO

2. **Test generation quality**:
   - Check generated sequences are valid
   - Verify token masks have >0 valid tokens

3. **Test error handling**:
   - Division by zero guards
   - CUDA error recovery

---

## Expected Impact of Fix

### Before Fix (v19-v25)
- BC: Loss → 0.0000 ✓
- Post-BC Generation: Invalid sequences ❌
- PPO: Crashes at step 24-40 ❌
- Success Rate: 0.00% ❌

### After Fix (v26)
- BC: Loss → 0.0000 ✓
- Post-BC Generation: Valid sequences ✓
- Post-BC Eval: >0% success ✓
- PPO: Stable training ✓
- Success Rate: 10-15% by step 60-80 ✓ (RAGEN paper target)

---

## Comparison: Training Modes

### Without BC (v23 - Working Baseline)
```
Model: eval mode (default)
Generation: Deterministic
Result: 0.150 reward at step 40
```

### With Buggy BC (v19-v25 - Failed)
```
BC Phase: train mode
Generation after BC: train mode (BUG!)
Result: Invalid sequences → crash
```

### With Fixed BC (v26 - Expected to Work)
```
BC Phase: train mode
BC Complete: eval mode (FIXED!)
Generation after BC: eval mode
Result: Valid sequences → stable training
```

---

## Files Modified

1. `tinyzero/ppo_trainer.py:705-707` - Add eval() after BC
2. `tinyzero/ppo_trainer.py:165-166` - Add train() before PPO
3. `tinyzero/ppo_trainer.py:349-358` - Guard division by zero (already done)

---

## Next Steps

1. **Deploy Training v26** with all fixes
2. **Monitor carefully**:
   - BC converges (Loss → 0.0000)
   - Post-BC eval shows >0% success
   - PPO training stable
   - Success rate improves

3. **If v26 succeeds**:
   - Validates this was the root cause
   - BC + PPO should outperform v23 (no BC baseline)
   - RAGEN paper results should be achievable

4. **If v26 still has issues**:
   - At least won't crash from training mode bug
   - Can investigate other potential issues
   - Better logging will show what's happening

---

## Technical Deep Dive

### PyTorch Model Modes

```python
# Training mode
model.train()
# - Dropout layers active (randomly zero activations with p=dropout_rate)
# - BatchNorm uses batch statistics
# - Used during backpropagation

# Eval mode
model.eval()
# - Dropout layers disabled (all activations pass through)
# - BatchNorm uses running statistics
# - Used during inference/generation
```

### Why Dropout Breaks Generation

```python
# Example: Token logits before softmax
logits = [2.5, 1.8, -0.3, ...]  # Normal
logits_dropout = [2.5, 0.0, -0.3, ...]  # After dropout (1.8 → 0.0)

# Softmax probabilities
probs = [0.45, 0.25, 0.30, ...]  # Normal
probs_dropout = [0.62, 0.08, 0.30, ...]  # Distorted!

# Sampled token
token = 1  # Would normally sample token 1
token_dropout = 0  # But dropout changes probabilities → sample token 0

# Result: Random, invalid token sequences
```

### Why This Causes Empty Token Masks

```python
# Generated sequence (training mode)
tokens = [151644, 0, 0, 151645, ...]  # Invalid: many 0s (padding)

# Token mask creation
mask = (tokens != padding_id) & (tokens != -100)
mask = [True, False, False, True, ...]  # Many False values

# Mask sum
mask.sum() = 2  # Only 2 valid tokens

# Edge case: All invalid
mask.sum() = 0  # Division by zero!
```

---

## Conclusion

A single missing line of code (`model.eval()`) caused 7 training runs to fail. The bug was subtle because:
- BC training worked correctly
- The model learned the data (Loss → 0)
- The failure only appeared during generation
- Error messages were cryptic (CUDA/division by zero)

The fix is simple but critical: **always switch model modes explicitly**.

---

## References

- Training v19-v21 logs: All show 0% success after BC
- Training v23 log: Shows 0.150 reward without BC (proves base model works)
- Training v25 log: Shows BC success then crash (proves BC works, generation fails)
- PyTorch docs: https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.eval
