# RAGEN Complete Implementation Plan

## Training v19 Analysis
- **Result**: 0.00% success rate (FAILED)
- **Root Cause**: Missing critical RAGEN components

## Required RAGEN Components (From Paper)

### 1. Behavior Cloning Warm-start ✅ DONE
- Location: `tinyzero/ppo_trainer.py:449-600`
- Status: Implemented, Loss = 0.0000 (converged)
- Duration: 20 steps

### 2. PPO with Trained Critic ✅ DONE
- Location: `tinyzero/ppo_trainer.py`
- Status: Fully implemented
- Config: γ=1.0, λ=1.0, clip_ε=0.2

### 3. Trajectory Filtering ❌ MISSING INTEGRATION
- **Code exists**: `ragen/uncertainty_filtering.py`
- **Problem**: NOT integrated into PPO trainer
- **Fix Required**:
  1. Enable in config: `uncertainty_filtering.enabled: true`
  2. Import `UncertaintyFilter` in `tinyzero/ppo_trainer.py`
  3. Initialize filter in `__init__`
  4. Call `filter_batch()` in `train_step()` before optimization

### 4. BC Regularization During PPO ❌ NOT VERIFIED
- **Code exists**: `ragen/multi_turn_ppo_trainer.py:217` (`inject_expert_demos`)
- **Problem**: Not clear if being called during PPO training
- **Fix Required**:
  1. Verify `inject_expert_demos()` is called every N steps
  2. Mix 20% expert demos into rollout batch
  3. Add to config: `bc_regularization.ratio: 0.2`

### 5. Curriculum Learning ⚠️ PARTIALLY DONE
- Status: Basic implementation exists
- Problem: Thresholds may be too high (15%, 20%, 25%)
- Fix: Start lower (5%, 10%, 15%) for initial learning

## Implementation Steps

### Step 1: Enable Trajectory Filtering
```python
# configs/ragen_webshop_ppo.yaml
uncertainty_filtering:
  enabled: true  # ENABLE THIS
  keep_percent: 0.50
  start_step: 20
```

### Step 2: Integrate into PPO Trainer
```python
# tinyzero/ppo_trainer.py - Add to __init__:
from ragen.uncertainty_filtering import UncertaintyFilter

self.uncertainty_filter = UncertaintyFilter(
    keep_percent=config.get('uncertainty_filtering', {}).get('keep_percent', 0.5)
)

# In train_step(), after rollout generation:
if self.config.get('uncertainty_filtering', {}).get('enabled', False):
    if self.uncertainty_filter.should_filter(self.step):
        rollout_batch, _, stats = self.uncertainty_filter.filter_batch(batch, rollout_batch)
        print(f"  Filtered batch: kept {stats['kept']}/{stats['kept'] + stats['filtered']}")
```

### Step 3: Enable BC Regularization
```python
# ragen/train_ragen.py - In training loop:
# Before calling apo_trainer.train_step():
if self.step % 5 == 0:  # Every 5 steps
    batch = self.apo_trainer.inject_expert_demos(batch, ratio=0.2)
```

### Step 4: Lower Curriculum Thresholds
```python
# configs/ragen_webshop_ppo.yaml
curriculum:
  stages:
    - products: 25
      threshold: 0.05  # Lower from 0.15
    - products: 50
      threshold: 0.10  # Lower from 0.20
    - products: 100
      threshold: 0.15  # Lower from 0.25
```

### Step 5: Add More BC Steps
```python
# ragen/train_ragen.py
# BC might be too short - try 30 steps instead of 20
self.apo_trainer.behavior_cloning_warmstart(num_steps=30)
```

## Testing Plan
1. Implement all changes
2. Deploy training v20
3. Monitor first 20 steps for success rate > 0%
4. If still 0%, investigate generated actions directly
5. May need to add action logging to diagnose format issues

## Expected Outcome
- Success rate should start improving after Step 20-40
- Trajectory filtering should reduce training variance
- BC regularization should prevent forgetting valid format
- Curriculum should help learn on easier tasks first
