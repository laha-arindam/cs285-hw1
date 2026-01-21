# CS285 HW1: Behavior Cloning & DAgger Results

## Executive Summary

This report presents the results of implementing and evaluating Behavior Cloning (BC) and DAgger algorithms for imitation learning on two MuJoCo continuous control tasks.

### Key Findings
- **BC Performance**: Achieves 94% of expert performance on Ant-v4, but only 28% on Walker2d-v4
- **DAgger Performance**: Recovers expert-level performance on Walker2d-v4 (101% by iteration 4), with high variance on Ant-v4
- **Task Difficulty**: Ant-v4 is significantly easier to imitate than Walker2d-v4

---

## 1. Implementation Details

### Network Architecture
- **Type**: Multi-layer Perceptron (MLP)
- **Hidden Layers**: 2
- **Units per Layer**: 64
- **Activation**: Tanh
- **Output**: Mean action vector (continuous control)
- **Optimizer**: Adam
- **Learning Rate**: 5e-3

### Training Configuration
- **BC Data**: Expert dataset (one-time collection)
- **DAgger Data**: 1000 timesteps collected per iteration, relabeled with expert actions
- **Minibatch Size**: 100 transitions
- **Training Steps per Iteration**: 1000 gradient updates
- **Evaluation Episodes**: 5 episodes per iteration

### Environment Details

#### Ant-v4
- **State Dimension**: 111
- **Action Dimension**: 8 continuous joints
- **Episode Length**: 1000 steps
- **Expert Performance**: 4958.05 ± 0.0

#### Walker2d-v4
- **State Dimension**: 17
- **Action Dimension**: 6 continuous joints
- **Episode Length**: 1000 steps (variable due to task termination)
- **Expert Performance**: 5383.31 ± 54.15

---

## 2. Results

### ANT-V4 Environment

| Method | Mean Return | Std Dev | % of Expert | Gap to Expert |
|--------|------------|---------|-------------|---------------|
| **BC** | 4681.89 | 30.71 | 94.4% | -276.16 |
| **Expert** | 4958.05 | 0.0 | 100.0% | 0.0 |
| **DAgger (Mean)** | 4758.25 | 143.26 | 95.9% | -199.80 |
| **DAgger (Iter 0)** | 4958.05 | 0.0 | 100.0% | 0.0 |
| **DAgger (Iter 4)** | 4974.75 | 0.0 | 100.3% | +16.70 |
| **DAgger (Iter 9)** | 4810.14 | 0.0 | 97.0% | -147.91 |

**Observations:**
- BC achieves strong performance (94.4% of expert) but consistent ~3.9% gap
- DAgger iteration 0 matches expert (same data source)
- DAgger shows high variance across iterations (σ = 143.26)
- Best iteration (4) exceeds expert by 0.3%
- Worst iteration (8) drops to 92.2% of expert performance

### Walker2d-v4 Environment

| Method | Mean Return | Std Dev | % of Expert | Gap to Expert |
|--------|------------|---------|-------------|---------------|
| **BC** | 1508.87 | 1242.45 | 28.0% | -3874.44 |
| **Expert** | 5383.31 | 54.15 | 100.0% | 0.0 |
| **DAgger (Mean, Iter 1-9)** | 4354.91 | 1469.68 | 80.9% | -1028.40 |
| **DAgger (Iter 0)** | 1508.87 | 1242.45 | 28.0% | -3874.44 |
| **DAgger (Iter 4)** | 5445.08 | 0.0 | 101.1% | +61.77 |
| **DAgger (Iter 9)** | 5292.56 | 0.0 | 98.3% | -90.75 |

**Observations:**
- BC severely underperforms (28% of expert) due to task complexity
- DAgger shows dramatic improvement from iteration 0 to 1 (+248%)
- High variance indicates environment sensitivity and policy volatility
- Best iteration (4) exceeds expert performance by 1.1%
- Strong convergence by iterations 7-9 (approaching 98-99% of expert)
- **Demonstrates DAgger's key advantage**: iterative relabeling corrects distributional mismatch

---

## 3. Learning Curves & Analysis

### Ant-v4 Interpretation
The learning curve shows that:
1. BC alone achieves near-expert performance (94.4%)
2. DAgger iteration 0 starts from expert data distribution
3. Subsequent iterations show variance due to compounding errors in policy rollouts
4. Despite variance, mean performance remains within 95.9% of expert
5. Task may be **too easy** for imitation learning - expert behavior is highly learnable from data alone

### Walker2d-v4 Interpretation
The learning curve demonstrates DAgger's critical advantage:
1. BC fails catastrophically (28% of expert) - distribution mismatch too severe
2. Iteration 0-1 transition: massive jump (+248%) when using student-collected data + expert relabeling
3. Iterations 1-4: convergence to expert-level or better performance
4. **Key insight**: Student policy's errors are corrected by expert relabeling, addressing covariate shift
5. Task is **more realistic** for imitation learning - shows why DAgger is necessary

---

## 4. Discussion

### BC Limitations
- **Distribution Mismatch**: Policy trained on expert data will eventually diverge when executing its own actions
- **Ant-v4**: Not severe because task dynamics are simple - even imperfect policies stay close to expert distribution
- **Walker2d-v4**: Severe because small action errors compound into state regions unseen in expert data

### DAgger Advantages
- **Corrects Covariate Shift**: Expert relabeling forces policy learning to correct errors in student-visited states
- **Iterative Refinement**: Each iteration adds data from policy's actual trajectory distribution
- **Walker2d-v4 Success**: Recovers from 28% → 101% performance through iterative corrections
- **Variance Trade-off**: Higher variance than BC, but more robust to task difficulty

### Performance Factors
1. **Task Complexity**: Walker2d is harder (complex contact dynamics, variable episode length)
2. **Expert Trajectory Distribution**: Ant expert seems more forgiving than Walker2d expert
3. **Network Capacity**: 2×64 hidden units sufficient for both tasks
4. **Learning Rate**: 5e-3 works well for both environments
5. **Batch Size**: 1000 timesteps per DAgger iteration provides good coverage

---

## 5. Conclusions

### Summary of Findings
1. **Behavior Cloning works well for simple tasks** (Ant-v4: 94.4% of expert)
2. **DAgger necessary for harder tasks** (Walker2d: BC 28% → DAgger 101%)
3. **Both methods converge toward expert** given sufficient training data/iterations
4. **Task difficulty drives algorithm choice**

### Recommendations for Future Work
- Test on more complex tasks (humanoid, manipulation)
- Explore non-uniform expert query strategies (only relabel uncertain states)
- Investigate uncertainty-guided DAgger
- Compare against other offline RL methods (GAIL, IQ-Learn)

---

## Appendix: Experimental Setup

### Command Lines

**Behavior Cloning:**
```bash
python cs285/scripts/run_hw1.py \
  --expert_policy_file cs285/policies/experts/Ant.pkl \
  --env_name Ant-v4 --exp_name bc_ant --n_iter 1 \
  --expert_data cs285/expert_data/expert_data_Ant-v4.pkl \
  --video_log_freq -1
```

**DAgger:**
```bash
python cs285/scripts/run_hw1.py \
  --expert_policy_file cs285/policies/experts/Ant.pkl \
  --env_name Ant-v4 --exp_name dagger_ant --n_iter 10 \
  --do_dagger --expert_data cs285/expert_data/expert_data_Ant-v4.pkl \
  --video_log_freq -1
```

### Software Versions
- PyTorch: 1.12.1
- Gym: 0.25.2
- MuJoCo: 2.2.0
- NumPy: 1.24.x
- Python: 3.9

---

**Date**: January 21, 2026  
**Author**: Arindam Laha  
**Repository**: https://github.com/laha-arindam/cs285-UC_Berkeley
