# Training Status - Nov 9, 2025

## Current Situation

**Problem:** WebShop training failing with 0% success across multiple attempts, wasting Modal H100 credits

**Decision:** Stop expensive cloud training, test locally on simpler environments first

---

## What We Tried (All Failed - 0% Success)

### Attempt 1: Full WebShop (Real Environment)
- **Result:** 0% success after 60 steps
- **Issue:** Too complex as first test

### Attempt 2: Medium WebShop (Simplified)
- **Result:** 0% success after 80 steps
- **Issue:** Mode collapse - model stuck repeating "search[cotton headphones]"
- **Metrics:** Reward 0.75, Loss -3.08 (deeply negative)

### Attempt 3: Medium WebShop + Fixed Rewards
- **Changes:** Reduced partial rewards (0.1→0.01), added repetition penalty (-0.05)
- **Result:** WORSE - 0% success after 100 steps
- **Metrics:** Reward -0.05, Loss -3.55 (even worse!)

---

## Root Cause Analysis

### The Problem:
Even with behavior cloning (SFT loss drops 9.0→0.77), RL training immediately collapses:

**Training pattern:**
```
Steps 0-10:   Rewards vary (0.7-0.9), some exploration
Steps 10-20:  Model finds "safe" action that gives consistent reward
Steps 20-100: STUCK - repeats same action, 0% success, negative loss
```

**What's failing:**
1. ✅ SFT works - model learns action format
2. ✅ Environment works - can manually solve tasks
3. ❌ RL fails - model doesn't explore, finds local optimum
4. ❌ Policy drift - loss goes deeply negative (moves away from SFT)

### Possible Causes:
1. **RL hyperparameters wrong** - KL coef, learning rate, beta too aggressive
2. **Reward structure issues** - Even "simple" rewards cause reward hacking
3. **Exploration problems** - Temperature/sampling not encouraging exploration
4. **Training code bugs** - Something fundamentally broken in A*PO implementation?
5. **Multi-turn complexity** - Model can't handle stateful interactions?

---

## New Approach: Test Simplest Possible Environment

### SimpleMaze Environment
```
Task: Get from (0,0) to (4,4) in 5x5 grid
Actions: up, down, left, right
Reward: +1.0 for goal, -0.01 per step
Success: 8 moves needed optimally
```

### Why This Helps:
- ✅ **Simplest RL task possible** - if this fails, training code is broken
- ✅ **Fast local testing** - no Modal credits burned
- ✅ **Clear signal** - either model learns or it doesn't
- ✅ **Easy to debug** - can see exactly what model generates

### Testing Plan:
1. ✓ Environment mechanics work
2. ✓ Expert demos valid
3. ⏳ Model can generate text
4. ⏳ Run 10-step SFT - does loss decrease?
5. ⏳ Run 10-step RL - do rewards improve?

---

## Files Created

### SimpleMaze Environment
- `ragen/environments/simple_maze.py` - 5x5 grid navigation
- `ragen/maze_expert_demos.py` - Optimal path demonstrations
- `test_maze_local.py` - Local sanity check script

### Analysis Documents
- `TRAINING_ANALYSIS.md` - Detailed analysis of Medium WebShop failure
- `ROOT_CAUSE_ANALYSIS.md` - (if exists)
- `IMPLEMENTATION_SUMMARY.md` - (if exists)

---

## Next Steps (In Order)

### If SimpleMaze Tests Pass:
1. Run 20-step SFT on maze - verify learning works
2. Run 20-step RL on maze - see if rewards improve
3. If maze works: scale up complexity gradually
4. If maze fails: debug training code itself

### If SimpleMaze Tests Fail:
1. Fix basic issues (imports, data loading, etc)
2. Verify A*PO implementation is correct
3. Check if any RL can work at all
4. May need to simplify to supervised learning first

---

## Cost Summary

**Modal Credits Used:** ~2-3 hours of H100 time across 5 failed training runs

**Lesson Learned:** Test locally on simple environments before expensive cloud training

---

## Key Questions Remaining

1. **User's previous 30-40% success:** What was different about that setup?
   - Different reward structure?
   - Different hyperparameters?
   - Different model/training approach?
   - User said they deleted those files 😞

2. **Why does SFT work but RL fail immediately?**
   - SFT loss drops from 9.0 → 0.77 ✅
   - RL training starts, rewards immediately collapse ❌

3. **Is A*PO implementation correct?**
   - Code looks reasonable but haven't validated on known-working environment

---

## Current Task

⏳ Running `test_maze_local.py` to validate basic setup works
- Loading Qwen 3B model (~2.6GB RAM)
- Will show if environment/demos/model all functional
- Then can try actual training

---

## Success Criteria

**Minimal success:** SimpleMaze gets >0% success rate after training
**Good success:** SimpleMaze gets >50% success after 50 steps
**Ready for WebShop:** SimpleMaze gets >80% success consistently

Until we can train SimpleMaze successfully, no point spending credits on WebShop.
