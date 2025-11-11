# LookOut Model Test Results

## Test Configuration

- **Checkpoint**: `checkpoints/best_model.pth`
- **Dataset Split**: `mini_val`
- **Dataset Size**: 81 samples
- **Batch Size**: 4
- **Test Date**: November 11, 2024
- **Model Epoch**: 6
- **Best Validation Loss**: 1374.8178

## Summary

The model was tested on the nuScenes mini validation set. The results show that while planning metrics are reasonable, forecasting and detection performance need significant improvement.

### Key Findings

- **Forecasting**: Very high error (SADE ~1747 m) - model is not learning trajectory prediction effectively
- **Diversity**: Very low (SASD ~0.025 m) - predictions lack diversity
- **Detection**: Low detection rate (6.8%) - missing most agents
- **Planning**: Reasonable performance (14.94 m error, 0 collisions)

---

## Detailed Metrics

### Detection Metrics

| Metric | Mean | Std | Min | Max |
|--------|------|-----|-----|-----|
| **Average Detections per Sample** | 3.86 | 0.64 | 1.0 | 4.0 |
| **Ground Truth Agents per Sample** | 57.81 | 10.83 | 37.0 | 75.0 |
| **Detection Rate** | 0.0681 (6.8%) | 0.0159 | 0.0263 | 0.1081 |

**Analysis**: The model is only detecting 6.8% of agents, which is extremely low. This suggests the detection module needs significant improvement.

---

### Forecasting Metrics

#### Scene Average Displacement Error (SADE)

| Metric | Mean (m) | Std (m) | Min (m) | Max (m) |
|--------|----------|---------|---------|---------|
| **Min SADE** | 1746.88 | 124.89 | 1483.47 | 1931.81 |
| **Mean SADE** | 1746.92 | 124.89 | 1483.52 | 1931.86 |

**Analysis**: The SADE values are extremely high (~1.7 km average error), indicating the model is not learning to predict trajectories accurately. This aligns with the training loss barely changing during training.

#### Final Displacement Error (FDE)

| Metric | Mean (m) | Std (m) | Min (m) | Max (m) |
|--------|----------|---------|---------|---------|
| **Min FDE** | 1744.42 | 124.80 | 1481.25 | 1929.16 |
| **Mean FDE** | 1744.42 | 124.80 | 1481.25 | 1929.16 |

**Analysis**: The final displacement error is also very high, confirming poor trajectory prediction performance.

#### Scene Average Scale Displacement (SASD) - Diversity Metric

| Metric | Mean (m) | Std (m) | Min (m) | Max (m) |
|--------|----------|---------|---------|---------|
| **Min SASD** | 0.0246 | 0.0009 | 0.0225 | 0.0261 |
| **Mean SASD** | 0.0342 | 0.0005 | 0.0329 | 0.0351 |

**Analysis**: The diversity is extremely low (~0.025 m), meaning all predicted trajectories are nearly identical. This suggests the CVAE is not learning diverse modes effectively.

#### Probability Metrics

| Metric | Mean | Std | Min | Max |
|--------|------|-----|-----|-----|
| **Probability Entropy** | 2.6943 | 0.0023 | 2.6907 | 2.6993 |
| **Probability Sum** | 1.0000 | 2.89e-08 | 0.9999 | 1.0000 |

**Analysis**: Probabilities are well-calibrated (sum to 1.0) and have reasonable entropy, indicating the scoring module is functioning correctly.

---

### Planning Metrics

| Metric | Mean | Std | Min | Max |
|--------|------|-----|-----|-----|
| **Progress (distance)** | 47.80 m | 28.77 m | 0.0 m | 111.43 m |
| **Planning Error** | 14.94 m | 11.44 m | 0.0 m | 33.18 m |
| **Collision Rate** | 0.0000 | 0.0000 | 0.0 | 0.0 |
| **Jerk (comfort)** | 0.0002 m/s³ | 0.0000 m/s³ | 0.0 | 0.0002 m/s³ |
| **Acceleration** | 0.0001 m/s² | 0.0000 m/s² | 0.0 | 0.0001 m/s² |

**Analysis**: 
- **Planning Error**: 14.94 m is reasonable for a 5-second prediction horizon
- **Collision Rate**: 0.0 is excellent - no collisions detected
- **Comfort Metrics**: Very low jerk and acceleration indicate smooth, comfortable trajectories
- **Progress**: 47.80 m average progress is reasonable

---

## Root Cause Analysis

The poor forecasting performance (SADE ~1747 m) is consistent with the training issues identified:

### 1. Single Scene Limitation
- **Issue**: Training was limited to only the first scene (~39 samples)
- **Impact**: Insufficient data diversity for learning generalizable patterns
- **Location**: `lookout/data/nuscenes_dataset.py` lines 72-74

### 2. Dummy KL Loss
- **Issue**: CVAE KL loss uses dummy zeros instead of real prior/posterior parameters
- **Impact**: CVAE is not properly trained, leading to poor latent space learning
- **Location**: `lookout/training/losses.py` lines 189-192

### 3. Loss Clamping
- **Issue**: Reconstruction loss clamped at 1000 m
- **Impact**: Actual errors may be much higher, but gradients are capped
- **Location**: `lookout/training/losses.py` line 64

### 4. Low Diversity
- **Issue**: SASD of 0.025 m indicates predictions are nearly identical
- **Impact**: Model cannot generate diverse scenarios for contingency planning
- **Cause**: Likely due to dummy KL loss preventing proper CVAE training

---

## Recommendations

### Immediate Actions

1. **Remove Single Scene Limitation**
   - Remove the code limiting training to first scene only
   - This will increase training samples from ~39 to ~160+ (all 8 mini_train scenes)
   - Expected: Better gradient estimates, more diverse training data

2. **Implement Real KL Loss**
   - Extract actual prior/posterior parameters from the forward pass
   - Use real KL loss instead of dummy zeros
   - Expected: Proper CVAE training, better latent space learning

3. **Adjust Loss Clamping**
   - Increase or remove reconstruction loss clamp
   - Allow model to see actual error magnitudes
   - Expected: Better gradient flow, faster convergence

4. **Improve Detection**
   - Detection rate of 6.8% is extremely low
   - Review detection module architecture and loss computation
   - Consider data augmentation or better anchor matching

### Long-term Improvements

1. **Increase Training Data**
   - Use full nuScenes dataset instead of mini version
   - Expected: Better generalization

2. **Hyperparameter Tuning**
   - Learning rate: Currently 0.005, may need adjustment
   - Batch size: Currently 8, could be increased with optimizations
   - Loss weights: Balance between reconstruction, diversity, and KL

3. **Architecture Improvements**
   - Review forecasting module architecture
   - Consider attention mechanisms for better agent interaction modeling
   - Improve detection backbone and feature extraction

---

## Comparison with Expected Performance

### Typical Performance Targets

- **SADE**: < 1.0 m (current: 1746.88 m) ❌
- **FDE**: < 2.0 m (current: 1744.42 m) ❌
- **SASD**: > 1.0 m (current: 0.025 m) ❌
- **Detection Rate**: > 80% (current: 6.8%) ❌
- **Planning Error**: < 5.0 m (current: 14.94 m) ⚠️
- **Collision Rate**: < 0.01 (current: 0.0) ✅

**Overall Assessment**: The model requires significant retraining with the fixes identified above to achieve acceptable performance.

---

## Files Generated

- **Test Results JSON**: `test_results.json`
- **Test Output Log**: `test_output.log`
- **This Report**: `TEST_RESULTS.md`

---

## Next Steps

1. Implement the training fixes identified in `plan_to_fix_training.md`
2. Retrain the model with all 8 mini_train scenes
3. Re-run testing to compare results
4. Iterate on improvements based on new results

---

*Generated: November 11, 2024*

