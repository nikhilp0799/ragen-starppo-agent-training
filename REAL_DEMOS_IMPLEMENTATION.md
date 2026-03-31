# Real Expert Demonstrations Implementation

## Date: November 10, 2025

## Problem Identified

Training v19-v21 all failed with 0.00% success rate despite BC converging perfectly (Loss → 0.0000). Root cause analysis revealed:

- **Root Cause**: Expert demonstrations in `ragen/expert_demos.py` used FAKE ASIN-instruction pairings
- **Impact**: BC trained model to generate incorrect ASINs → PPO evaluation failed → Mode collapse
- **Evidence**: Training v21 diagnostic logs showed gibberish outputs: "quarterly quarterly quarterly..."

## Solution Implemented

Generated REAL expert demonstrations using actual WebShop ASIN-instruction pairs from the database.

### 1. Generated Real Expert Demonstrations

**Script**: `scripts/generate_real_expert_demos_v2.py`

**Approach**:
- Load `items_human_ins.json` from WebShop database (10,136 ASINs)
- Extract ASIN-instruction pairs that are correctly matched
- Generate 30 demonstrations with trajectory: `search[instruction]` → `click[ASIN]` → `buy now`

**Output**: `ragen/real_expert_demos.py` containing 30 real demonstrations

**Sample Demonstration**:
```python
{
    'instruction': "i'm looking for a blue wireless bluetooth headphones.",
    'asin': 'B09QKP7XQL',
    'actions': [
        "search[i'm looking for a blue wireless bluetooth headphones.]",
        'click[B09QKP7XQL]',
        'buy now'
    ],
    'rewards': [0.0, 0.0, 1.0],
    'total_reward': 1.0,
    'success': True
}
```

### 2. Updated PPO Trainer

**File**: `ragen/multi_turn_ppo_trainer.py:240-242`

**Change**:
```python
# OLD (fake demos):
from ragen.expert_demos import get_expert_demos
expert_demos = get_expert_demos()

# NEW (real demos):
from ragen.real_expert_demos import get_real_expert_demos
expert_demos = get_real_expert_demos()
```

### 3. Re-enabled BC Warm-start

**File**: `ragen/train_ragen.py:639-644`

**Change**:
```python
# OLD (disabled):
self.log("\n⚠️  SKIPPING BC warm-start (fake demos cause mode collapse)")
# self.apo_trainer.behavior_cloning_warmstart(num_steps=30)

# NEW (enabled with real demos):
self.log("\n✓ Starting BC warm-start with REAL expert demonstrations...")
self.apo_trainer.behavior_cloning_warmstart(num_steps=30)
```

### 4. Re-enabled BC Regularization

**File**: `ragen/train_ragen.py:384-386`

**Change**:
```python
# OLD (disabled):
# batch = self.apo_trainer.inject_expert_demos(batch, ratio=0.2)

# NEW (enabled with real demos):
batch = self.apo_trainer.inject_expert_demos(batch, ratio=0.2)
```

## Complete RAGEN Pipeline Now Active

All RAGEN paper components are now implemented with REAL data:

1. ✅ **BC Warm-start** (30 steps) with REAL demos
2. ✅ **PPO Training** with trained critic
3. ✅ **Trajectory Filtering** (StarPO-S) for stability
4. ✅ **BC Regularization** (20% demo injection) with REAL demos
5. ✅ **Curriculum Learning** (25 → 50 → 100 products)

## Expected Outcomes

Based on this fix, we expect:

1. **BC Convergence**: BC should still converge (Loss → 0.0000) but now with valid actions
2. **Positive Evaluation**: After BC, evaluation should show >0% success rate
3. **PPO Improvement**: PPO should improve from BC baseline instead of collapsing
4. **Target Success Rate**: 10-15% success rate by step 60-80 (RAGEN paper results)

## Next Steps

1. **Deploy Training v24** with full RAGEN + real BC
2. **Monitor BC Phase**: Verify BC converges AND evaluation shows >0% success
3. **Monitor PPO Phase**: Verify success rate improves from BC baseline
4. **Compare Results**: v24 (with real BC) vs v23 (without BC)

## Files Modified

1. `scripts/generate_real_expert_demos_v2.py` - NEW (demo generator)
2. `ragen/real_expert_demos.py` - NEW (30 real demos)
3. `ragen/multi_turn_ppo_trainer.py` - Updated to use real demos
4. `ragen/train_ragen.py` - Re-enabled BC warm-start and regularization

## Training History

- v1-v18: Various implementation fixes
- v19-v21: Complete RAGEN but 0% success (fake demos)
- v22: No BC, interrupted
- v23: No BC, detached (baseline comparison)
- **v24**: NEXT - Full RAGEN with REAL BC demonstrations
