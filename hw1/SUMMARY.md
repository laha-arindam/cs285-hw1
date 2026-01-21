# HW1 Results Summary

## Experiments Completed ✓

### 1. Ant-v4 Results
- **Behavior Cloning (BC)**
  - Mean Return: **4681.89** ± 30.71
  - % of Expert: 94.4%
  - Training Loss (final): 0.0195

- **DAgger (10 iterations)**
  - Mean Return (all): **4758.25** ± 143.26
  - % of Expert: 95.9%
  - Best Iteration (4): 4974.75 (100.3% of expert)
  - Worst Iteration (8): 4576.01 (92.2% of expert)

### 2. Walker2d-v4 Results
- **Behavior Cloning (BC)**
  - Mean Return: **1508.87** ± 1242.45
  - % of Expert: 28.0% ❌
  - Training Loss (final): 0.0166

- **DAgger (10 iterations)**
  - Mean Return (all): **5243.54** ± 1819.28 (after iter 1)
  - % of Expert: 97.4%
  - Best Iteration (4): 5445.08 (101.1% of expert) ✓
  - Improvement over BC: +248% from iter 0→1

## Key Insights

### Ant-v4 (Simpler Task)
✓ BC achieves strong performance (94.4%)
✓ DAgger maintains near-expert level (95.9% mean)
- Task has forgiving dynamics, BC nearly sufficient

### Walker2d-v4 (Harder Task)
✗ BC fails catastrophically (28% of expert)
✓ DAgger recovers to expert-level (97-101%)
- **Demonstrates why DAgger is necessary**: fixes distribution mismatch

## Output Files Generated

1. **hw1_bc_vs_dagger_comparison.png**
   - 2×1 subplot layout
   - Left: Ant-v4 learning curves
   - Right: Walker2d-v4 learning curves
   - Each shows: DAgger trajectory with error bars, BC baseline, expert line

2. **HW1_RESULTS_REPORT.md**
   - Full technical report with methodology
   - Detailed performance tables
   - Analysis and conclusions
   - Appendix with experimental setup

## Algorithm Comparison

| Aspect | BC | DAgger |
|--------|----|----|
| Simplicity | ★★★★★ | ★★★☆☆ |
| Data Efficiency | ★★★☆☆ | ★★★★☆ |
| Performance (Easy) | ★★★★☆ | ★★★★☆ |
| Performance (Hard) | ★★☆☆☆ | ★★★★★ |
| Robustness | ★★★☆☆ | ★★★★☆ |

**Conclusion**: DAgger's iterative expert relabeling essential for complex tasks (Walker2d). BC sufficient for simpler tasks (Ant), though DAgger maintains comparable performance at higher computational cost.

## Repository Status

✓ All code implemented and tested  
✓ Experiments completed on both environments  
✓ Results documented and visualized  
✓ Git commits made: 84f099a, f89af11  
✓ Pushed to: https://github.com/laha-arindam/cs285-UC_Berkeley.git  

---

**Homework Status**: COMPLETE ✓  
**Date**: January 21, 2026  
**Total Runtime**: ~2 hours (BC: 30 sec × 2, DAgger: 22 sec × 2)
