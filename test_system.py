#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单测试脚本 - 验证孤立森林-DBSCAN串联异常检测系统
"""

import sys
from pathlib import Path
import numpy as np

# 添加src目录到路径
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from utils.config_loader import load_config
from data.data_processor import DataProcessor
from features.feature_extractor import FeatureExtractor
from models.isolation_forest_detector import IsolationForestDetector
from models.dbscan_clusterer import DBSCANClusterer
from models.comparison_models import KNNAnomalyDetector, OneClassSVMDetector


def generate_mock_data(n_samples: int = 200, sequence_length: int = 50, 
                        n_syscalls: int = 30, anomaly_ratio: float = 0.1):
    """
    生成模拟系统调用数据
    """
    np.random.seed(42)
    
    # 正常系统调用分布
    normal_probs = np.zeros(n_syscalls)
    normal_probs[:8] = [0.2, 0.15, 0.12, 0.1, 0.08, 0.07, 0.06, 0.05]
    remaining = 1.0 - normal_probs.sum()
    normal_probs[8:] = remaining / (n_syscalls - 8)
    
    # 生成样本
    X = []
    y = []
    
    n_normal = int(n_samples * (1 - anomaly_ratio))
    n_anomaly = n_samples - n_normal
    
    # 正常样本
    for _ in range(n_normal):
        seq = np.random.choice(n_syscalls, size=sequence_length, p=normal_probs)
        X.append(seq)
        y.append(1)  # 正常
    
    # 异常样本（罕见系统调用集中出现）
    for _ in range(n_anomaly):
        seq = np.random.choice(n_syscalls, size=sequence_length, p=normal_probs)
        # 注入异常模式
        start = np.random.randint(0, sequence_length - 15)
        seq[start:start+15] = np.random.choice(range(25, 30), size=15)
        X.append(seq)
        y.append(-1)  # 异常
    
    return np.array(X), np.array(y)


def extract_features_from_sequences(sequences, feature_extractor, window_size=10):
    """
    从序列中提取特征
    """
    windows = []
    for seq_idx, sequence in enumerate(sequences):
        n = len(sequence)
        for i in range(0, n - window_size + 1, 5):
            window_syscalls = sequence[i:i + window_size]
            window_times = np.zeros(window_size)
            
            windows.append({
                'sequence_idx': seq_idx,
                'window_idx': i // 5,
                'syscalls': window_syscalls,
                'time_intervals': window_times
            })
    
    features, feature_names = feature_extractor.extract_features_from_windows(windows)
    features = feature_extractor.normalize_features(features, fit=True)
    
    return features, windows


def test_isolation_forest(config, X_train, X_test, y_test):
    """
    测试孤立森林
    """
    print("\n" + "="*50)
    print("测试孤立森林异常检测")
    print("="*50)
    
    detector = IsolationForestDetector(config)
    
    # 训练
    print("训练模型...")
    detector.fit(X_train)
    
    # 预测
    print("检测异常...")
    predictions, scores = detector.predict(X_test)
    
    # 评估
    n_anomalies = sum(predictions == -1)
    print(f"检测到 {n_anomalies} 个异常点")
    
    # 计算准确率
    correct = sum(predictions == y_test)
    accuracy = correct / len(y_test)
    print(f"准确率: {accuracy:.4f}")
    
    # 测试自适应阈值
    print("\n测试自适应阈值...")
    print(f"当前阈值: {detector.current_threshold:.4f}")
    
    return predictions, scores


def test_dbscan(config, anomaly_features):
    """
    测试DBSCAN聚类
    """
    print("\n" + "="*50)
    print("测试DBSCAN二次聚类")
    print("="*50)
    
    if len(anomaly_features) < 3:
        print("异常样本太少，跳过DBSCAN测试")
        return None, None
    
    clusterer = DBSCANClusterer(config)
    
    # 自动调参并聚类
    print("自动调参并聚类...")
    labels = clusterer.auto_tune_and_cluster(anomaly_features)
    
    # 获取聚类信息
    info = clusterer.get_cluster_info(anomaly_features)
    
    n_clusters = info.get('n_clusters', 0)
    n_noise = info.get('n_noise', 0)
    
    print(f"聚类结果: {n_clusters} 个簇，{n_noise} 个噪声点")
    
    for cluster_name, cluster_data in info.get('clusters', {}).items():
        size = cluster_data.get('size', 0)
        print(f"  {cluster_name}: {size} 个样本")
    
    return labels, info


def test_comparison_models(config, X_train, X_test, y_test):
    """
    测试kNN和单类SVM
    """
    print("\n" + "="*50)
    print("测试kNN和单类SVM对比模型")
    print("="*50)
    
    # 只使用正常样本训练
    X_train_normal = X_train
    
    # 测试kNN
    print("\n测试kNN...")
    knn = KNNAnomalyDetector(config)
    knn.fit(X_train_normal)
    
    knn_pred, knn_scores = knn.predict(X_test)
    knn_correct = sum(knn_pred == y_test)
    knn_accuracy = knn_correct / len(y_test)
    print(f"kNN 准确率: {knn_accuracy:.4f}")
    
    # 测试单类SVM
    print("\n测试单类SVM...")
    svm = OneClassSVMDetector(config)
    svm.fit(X_train_normal)
    
    svm_pred, svm_scores = svm.predict(X_test)
    svm_correct = sum(svm_pred == y_test)
    svm_accuracy = svm_correct / len(y_test)
    print(f"单类SVM 准确率: {svm_accuracy:.4f}")
    
    return {
        'knn': {'accuracy': knn_accuracy, 'predictions': knn_pred},
        'svm': {'accuracy': svm_accuracy, 'predictions': svm_pred}
    }


def main():
    """
    主测试函数
    """
    print("孤立森林-DBSCAN串联异常检测系统测试")
    print("="*60)
    
    # 加载配置
    print("\n加载配置文件...")
    config = load_config()
    print("配置加载成功")
    
    # 生成模拟数据
    print("\n生成模拟数据...")
    sequences, labels = generate_mock_data(
        n_samples=200, 
        sequence_length=50,
        n_syscalls=30,
        anomaly_ratio=0.15
    )
    print(f"生成 {len(sequences)} 个序列，异常比例: 15%")
    
    # 提取特征
    print("\n提取特征...")
    feature_extractor = FeatureExtractor(config)
    features, windows = extract_features_from_sequences(sequences, feature_extractor)
    print(f"特征维度: {features.shape}")
    
    # 分割数据集
    from sklearn.model_selection import train_test_split
    
    # 为每个窗口生成标签（如果所属序列是异常的，则窗口也是异常的）
    window_labels = []
    for window in windows:
        seq_idx = window['sequence_idx']
        window_labels.append(labels[seq_idx])
    window_labels = np.array(window_labels)
    
    X_train, X_test, y_train, y_test = train_test_split(
        features, window_labels, test_size=0.3, random_state=42, stratify=window_labels
    )
    
    print(f"训练集大小: {len(X_train)}")
    print(f"测试集大小: {len(X_test)}")
    
    # 测试孤立森林
    if_pred, if_scores = test_isolation_forest(config, X_train, X_test, y_test)
    
    # 提取检测到的异常点进行DBSCAN聚类
    anomaly_indices = np.where(if_pred == -1)[0]
    if len(anomaly_indices) > 0:
        anomaly_features = X_test[anomaly_indices]
        print(f"\n提取 {len(anomaly_features)} 个异常样本进行DBSCAN聚类")
        
        # 测试DBSCAN
        dbscan_labels, dbscan_info = test_dbscan(config, anomaly_features)
    else:
        print("\n未检测到异常点，跳过DBSCAN测试")
    
    # 测试对比模型
    comparison_results = test_comparison_models(config, X_train, X_test, y_test)
    
    print("\n" + "="*60)
    print("测试完成！")
    print("="*60)
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
