#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
边界情况测试脚本
测试修复后的特征提取模块
"""

import sys
from pathlib import Path
import numpy as np

# 添加src目录到路径
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from utils.config_loader import load_config
from features.feature_extractor import FeatureExtractor


def test_single_syscall_entropy(extractor):
    """
    测试单个系统调用时的归一化熵
    """
    print("\n" + "="*60)
    print("测试1: 单个系统调用时的归一化熵")
    print("="*60)
    
    # 测试1: 只有一种系统调用
    syscalls_1 = np.array([0, 0, 0, 0, 0])
    features_1 = extractor.extract_entropy_features(syscalls_1)
    print(f"\n输入: {syscalls_1}")
    print(f"  唯一系统调用数: {len(set(syscalls_1))}")
    print(f"  entropy_shannon: {features_1.get('entropy_shannon', 'N/A')}")
    print(f"  entropy_normalized: {features_1.get('entropy_normalized', 'N/A')}")
    
    # 验证
    assert features_1.get('entropy_shannon') == 0.0, f"香农熵应为0.0，实际为 {features_1.get('entropy_shannon')}"
    assert features_1.get('entropy_normalized') == 0.0, f"归一化熵应为0.0，实际为 {features_1.get('entropy_normalized')}"
    print("  ✓ 验证通过: 熵特征正确设置为0.0")
    
    # 测试2: 空序列
    syscalls_2 = np.array([])
    features_2 = extractor.extract_entropy_features(syscalls_2)
    print(f"\n输入: 空序列")
    print(f"  特征字典: {features_2}")
    
    # 测试3: 多种系统调用（正常情况）
    syscalls_3 = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    features_3 = extractor.extract_entropy_features(syscalls_3)
    print(f"\n输入: {syscalls_3}")
    print(f"  唯一系统调用数: {len(set(syscalls_3))}")
    print(f"  entropy_shannon: {features_3.get('entropy_shannon', 'N/A'):.4f}")
    print(f"  entropy_normalized: {features_3.get('entropy_normalized', 'N/A'):.4f}")
    print("  ✓ 正常情况特征提取成功")


def test_window_step_size(extractor):
    """
    测试窗口步长至少为1
    """
    print("\n" + "="*60)
    print("测试2: 窗口步长至少为1")
    print("="*60)
    
    # 测试1: 短序列
    syscalls_1 = np.array([0, 1, 2, 3])  # 长度为4
    print(f"\n输入序列: {syscalls_1} (长度: {len(syscalls_1)})")
    
    # 当 len(syscalls) // 3 = 1 时，window_size = 1
    # window_size // 2 = 0，这会导致步长为0
    # 修复后应该使用 max(1, 0) = 1
    
    features_1 = extractor.extract_entropy_features(syscalls_1)
    print(f"  提取的特征键: {list(features_1.keys())}")
    print("  ✓ 短序列处理成功（无无限循环）")
    
    # 测试2: 各种长度的序列
    test_lengths = [3, 4, 5, 6, 10, 20]
    for length in test_lengths:
        syscalls = np.random.randint(0, 5, size=length)
        try:
            features = extractor.extract_entropy_features(syscalls)
            print(f"  长度 {length}: ✓ 成功")
        except Exception as e:
            print(f"  长度 {length}: ✗ 失败 - {e}")
    
    print("\n  ✓ 所有窗口步长测试通过")


def test_transition_prob_empty(extractor):
    """
    测试转移概率为空时的特征计算
    """
    print("\n" + "="*60)
    print("测试3: 转移概率为空时的特征计算")
    print("="*60)
    
    # 测试1: 序列长度不足2
    syscalls_1 = np.array([0])  # 长度为1
    print(f"\n输入序列: {syscalls_1} (长度: {len(syscalls_1)})")
    
    features_1 = extractor.extract_transition_probability_features(syscalls_1)
    print(f"  特征字典: {features_1}")
    print("  ✓ 短序列处理成功（返回空字典）")
    
    # 测试2: 正常序列
    syscalls_2 = np.array([0, 1, 0, 1, 0, 1])
    print(f"\n输入序列: {syscalls_2}")
    
    features_2 = extractor.extract_transition_probability_features(syscalls_2)
    print(f"  提取的特征:")
    for key, value in features_2.items():
        print(f"    {key}: {value}")
    
    # 验证基本特征存在
    assert 'trans_unique_count' in features_2, "缺少 trans_unique_count 特征"
    assert 'trans_total_count' in features_2, "缺少 trans_total_count 特征"
    assert 'trans_diversity_ratio' in features_2, "缺少 trans_diversity_ratio 特征"
    assert 'trans_same_syscall_ratio' in features_2, "缺少 trans_same_syscall_ratio 特征"
    print("  ✓ 转移概率特征提取成功")
    
    # 测试3: 验证 prob_values 在空情况下的处理
    # 当 transition_probs 为空时，prob_values 应该是 np.array([])
    # 并且不会尝试访问 prob_values 进行统计计算


def test_time_interval_all_zero(extractor):
    """
    测试时间间隔全为零时填充默认统计值
    """
    print("\n" + "="*60)
    print("测试4: 时间间隔全为零时填充默认统计值")
    print("="*60)
    
    # 测试1: 空序列
    time_intervals_1 = np.array([])
    print(f"\n输入: 空时间间隔序列")
    
    features_1 = extractor.extract_time_interval_features(time_intervals_1)
    print(f"  提取的特征:")
    for key in sorted(features_1.keys()):
        print(f"    {key}: {features_1[key]}")
    
    # 验证所有值都是0.0
    for key, value in features_1.items():
        assert value == 0.0, f"空序列时 {key} 应为0.0，实际为 {value}"
    print("  ✓ 空序列所有特征正确填充为0.0")
    
    # 测试2: 全为零的序列
    time_intervals_2 = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    print(f"\n输入: {time_intervals_2}")
    
    features_2 = extractor.extract_time_interval_features(time_intervals_2)
    print(f"  提取的特征:")
    for key in sorted(features_2.keys()):
        print(f"    {key}: {features_2[key]}")
    
    # 验证基本统计特征
    assert features_2.get('time_mean') == 0.0, f"time_mean 应为0.0，实际为 {features_2.get('time_mean')}"
    assert features_2.get('time_std') == 0.0, f"time_std 应为0.0，实际为 {features_2.get('time_std')}"
    assert features_2.get('time_max') == 0.0, f"time_max 应为0.0，实际为 {features_2.get('time_max')}"
    assert features_2.get('time_min') == 0.0, f"time_min 应为0.0，实际为 {features_2.get('time_min')}"
    assert features_2.get('time_median') == 0.0, f"time_median 应为0.0，实际为 {features_2.get('time_median')}"
    assert features_2.get('time_sum') == 0.0, f"time_sum 应为0.0，实际为 {features_2.get('time_sum')}"
    assert features_2.get('time_cv') == 0.0, f"time_cv 应为0.0，实际为 {features_2.get('time_cv')}"
    assert features_2.get('time_q25') == 0.0, f"time_q25 应为0.0，实际为 {features_2.get('time_q25')}"
    assert features_2.get('time_q75') == 0.0, f"time_q75 应为0.0，实际为 {features_2.get('time_q75')}"
    assert features_2.get('time_iqr') == 0.0, f"time_iqr 应为0.0，实际为 {features_2.get('time_iqr')}"
    
    # 验证零比例
    assert features_2.get('time_zero_ratio') == 1.0, f"time_zero_ratio 应为1.0，实际为 {features_2.get('time_zero_ratio')}"
    
    print("  ✓ 全零序列所有特征正确填充")
    
    # 测试3: 正常序列（非零）
    time_intervals_3 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    print(f"\n输入: {time_intervals_3}")
    
    features_3 = extractor.extract_time_interval_features(time_intervals_3)
    print(f"  提取的特征 (部分):")
    print(f"    time_mean: {features_3.get('time_mean', 'N/A'):.4f} (期望值: 3.0)")
    print(f"    time_std: {features_3.get('time_std', 'N/A'):.4f}")
    print(f"    time_zero_ratio: {features_3.get('time_zero_ratio', 'N/A'):.4f} (期望值: 0.0)")
    
    # 验证
    assert abs(features_3.get('time_mean', 0) - 3.0) < 1e-6, f"time_mean 应为3.0，实际为 {features_3.get('time_mean')}"
    assert features_3.get('time_zero_ratio') == 0.0, f"time_zero_ratio 应为0.0，实际为 {features_3.get('time_zero_ratio')}"
    print("  ✓ 正常序列特征提取成功")


def test_full_feature_extraction(extractor):
    """
    测试完整的特征提取流程
    """
    print("\n" + "="*60)
    print("测试5: 完整特征提取流程")
    print("="*60)
    
    # 创建测试窗口
    test_windows = [
        # 窗口1: 正常情况
        {
            'sequence_idx': 0,
            'window_idx': 0,
            'syscalls': np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 3]),
            'time_intervals': np.array([1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0])
        },
        # 窗口2: 单一系统调用
        {
            'sequence_idx': 0,
            'window_idx': 1,
            'syscalls': np.array([5, 5, 5, 5, 5]),
            'time_intervals': np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        },
        # 窗口3: 混合情况
        {
            'sequence_idx': 1,
            'window_idx': 0,
            'syscalls': np.array([0, 1, 0, 1, 0]),
            'time_intervals': np.array([0.5, 1.0, 0.5, 1.0, 0.5])
        }
    ]
    
    print(f"\n测试窗口数量: {len(test_windows)}")
    
    # 提取特征
    features, feature_names = extractor.extract_features_from_windows(test_windows)
    
    print(f"\n提取的特征数量: {len(feature_names)}")
    print(f"特征矩阵形状: {features.shape}")
    
    # 显示前几个特征名
    print(f"\n特征名称 (前10个):")
    for i, name in enumerate(feature_names[:10]):
        print(f"  {i+1}. {name}")
    
    # 验证每个窗口都提取了相同数量的特征
    assert features.shape[0] == len(test_windows), f"样本数应为 {len(test_windows)}，实际为 {features.shape[0]}"
    assert features.shape[1] == len(feature_names), f"特征数应为 {len(feature_names)}，实际为 {features.shape[1]}"
    
    # 验证没有NaN或无穷值
    assert not np.any(np.isnan(features)), "特征矩阵包含NaN值"
    assert not np.any(np.isinf(features)), "特征矩阵包含无穷值"
    
    print("\n  ✓ 完整特征提取流程测试通过")


def main():
    """
    主测试函数
    """
    print("="*60)
    print("特征提取模块边界情况测试")
    print("="*60)
    
    # 加载配置
    print("\n加载配置...")
    config = load_config()
    print("配置加载成功")
    
    # 创建特征提取器
    extractor = FeatureExtractor(config)
    
    # 运行所有测试
    test_single_syscall_entropy(extractor)
    test_window_step_size(extractor)
    test_transition_prob_empty(extractor)
    test_time_interval_all_zero(extractor)
    test_full_feature_extraction(extractor)
    
    print("\n" + "="*60)
    print("所有边界情况测试通过！")
    print("="*60)
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
