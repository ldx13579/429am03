#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化版边界情况测试脚本
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / 'src'))

from utils.config_loader import load_config
from features.feature_extractor import FeatureExtractor


def main():
    print("="*60)
    print("Feature Extractor Edge Case Tests")
    print("="*60)
    
    config = load_config()
    extractor = FeatureExtractor(config)
    
    passed = 0
    failed = 0
    
    # Test 1: Single syscall entropy
    print("\n[Test 1] Single syscall entropy")
    syscalls = np.array([0, 0, 0, 0, 0])
    features = extractor.extract_entropy_features(syscalls)
    
    print(f"  Input: {syscalls}")
    print(f"  Unique syscalls: {len(set(syscalls))}")
    print(f"  entropy_shannon: {features.get('entropy_shannon')}")
    print(f"  entropy_normalized: {features.get('entropy_normalized')}")
    
    if features.get('entropy_shannon') == 0.0 and features.get('entropy_normalized') == 0.0:
        print("  [PASS] Entropy features correctly set to 0.0")
        passed += 1
    else:
        print("  [FAIL] Expected both entropy values to be 0.0")
        failed += 1
    
    # Test 2: Empty time intervals
    print("\n[Test 2] Empty time intervals")
    time_intervals = np.array([])
    features = extractor.extract_time_interval_features(time_intervals)
    
    print(f"  Input: empty array")
    print(f"  Number of features: {len(features)}")
    
    all_zero = all(v == 0.0 for v in features.values())
    if all_zero and len(features) > 0:
        print("  [PASS] All features filled with 0.0")
        passed += 1
    else:
        print(f"  [FAIL] Expected all zeros with {len(features)} features")
        failed += 1
    
    # Test 3: All zero time intervals
    print("\n[Test 3] All zero time intervals")
    time_intervals = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    features = extractor.extract_time_interval_features(time_intervals)
    
    print(f"  Input: {time_intervals}")
    print(f"  time_mean: {features.get('time_mean')}")
    print(f"  time_std: {features.get('time_std')}")
    print(f"  time_zero_ratio: {features.get('time_zero_ratio')}")
    
    if (features.get('time_mean') == 0.0 and 
        features.get('time_std') == 0.0 and 
        features.get('time_zero_ratio') == 1.0):
        print("  [PASS] All zero intervals handled correctly")
        passed += 1
    else:
        print("  [FAIL] Expected time_zero_ratio=1.0 and stats=0.0")
        failed += 1
    
    # Test 4: Short sequence (window step size)
    print("\n[Test 4] Short sequence (window step size)")
    syscalls = np.array([0, 1, 2, 3])  # length 4
    print(f"  Input: {syscalls} (length: {len(syscalls)})")
    
    try:
        features = extractor.extract_entropy_features(syscalls)
        print(f"  Features extracted: {list(features.keys())}")
        print("  [PASS] No infinite loop, processing completed")
        passed += 1
    except Exception as e:
        print(f"  [FAIL] Error: {e}")
        failed += 1
    
    # Test 5: Transition probability with length < 2
    print("\n[Test 5] Transition probability with short sequence")
    syscalls = np.array([0])  # length 1
    features = extractor.extract_transition_probability_features(syscalls)
    
    print(f"  Input: {syscalls} (length: {len(syscalls)})")
    print(f"  Features: {features}")
    
    if len(features) == 0:
        print("  [PASS] Returns empty dict for short sequence")
        passed += 1
    else:
        print("  [FAIL] Expected empty dict")
        failed += 1
    
    # Test 6: Normal case verification
    print("\n[Test 6] Normal case verification")
    syscalls = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    time_intervals = np.array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    
    entropy_features = extractor.extract_entropy_features(syscalls)
    time_features = extractor.extract_time_interval_features(time_intervals)
    
    print(f"  Syscalls: {syscalls}")
    print(f"  Time intervals: {time_intervals}")
    print(f"  entropy_shannon: {entropy_features.get('entropy_shannon', 0):.4f}")
    print(f"  time_mean: {time_features.get('time_mean', 0):.4f} (expected: 2.0)")
    
    if abs(time_features.get('time_mean', 0) - 2.0) < 1e-6:
        print("  [PASS] Normal case features calculated correctly")
        passed += 1
    else:
        print("  [FAIL] Time mean calculation incorrect")
        failed += 1
    
    # Summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    print(f"  Passed: {passed}")
    print(f"  Failed: {failed}")
    print(f"  Total:  {passed + failed}")
    
    if failed == 0:
        print("\n[SUCCESS] All edge case tests passed!")
        return 0
    else:
        print("\n[FAILURE] Some tests failed")
        return 1


if __name__ == '__main__':
    sys.exit(main())
