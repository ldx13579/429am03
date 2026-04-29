#!/usr/bin/env python3
"""
增量式两级检测系统测试脚本
测试随机哈希森林 + HDBSCAN + 异常解释模块
"""

import sys
import os
import numpy as np
import yaml
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))


def load_config():
    """加载配置"""
    config_path = os.path.join(os.path.dirname(__file__), 'config', 'config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def generate_test_data(n_normal=200, n_anomalies=50, n_features=16, random_state=42):
    """
    生成测试数据
    
    参数:
        n_normal: 正常样本数量
        n_anomalies: 异常样本数量
        n_features: 特征维度
        random_state: 随机种子
        
    返回:
        normal_features: 正常样本特征
        anomaly_features: 异常样本特征
        feature_names: 特征名称
    """
    np.random.seed(random_state)
    
    # 生成正常样本（多变量正态分布）
    mean_normal = np.zeros(n_features)
    cov_normal = np.eye(n_features) * 0.5
    normal_features = np.random.multivariate_normal(mean_normal, cov_normal, n_normal)
    
    # 生成异常样本（偏移的分布）
    mean_anomaly = np.ones(n_features) * 3.0
    cov_anomaly = np.eye(n_features) * 2.0
    anomaly_features = np.random.multivariate_normal(mean_anomaly, cov_anomaly, n_anomalies)
    
    # 特征名称
    feature_names = [
        'freq_most_common', 'freq_least_common', 'freq_std',
        'entropy_shannon', 'entropy_normalized',
        'time_mean', 'time_std', 'time_min', 'time_max', 'time_median',
        'trans_mean', 'trans_std', 'trans_min', 'trans_max',
        'trans_rare_ratio', 'trans_diversity'
    ]
    
    return normal_features, anomaly_features, feature_names


def test_random_hash_forest(config):
    """测试随机哈希森林"""
    logger.info("=" * 60)
    logger.info("测试1: 随机哈希森林 (Random Hash Forest)")
    logger.info("=" * 60)
    
    from models.random_hash_forest import RandomHashForest
    
    # 生成数据
    normal_features, anomaly_features, _ = generate_test_data(n_normal=100, n_anomalies=20)
    
    # 初始化
    rhf = RandomHashForest(config)
    rhf.fit(normal_features)
    logger.info(f"随机哈希森林训练完成，树数量: {rhf.n_estimators}")
    
    # 在线预测
    logger.info("\n在线预测测试:")
    
    # 正常样本预测
    for i in range(min(5, len(normal_features))):
        label, score, confidence = rhf.predict_online(normal_features[i])
        label_str = "正常" if label == 1 else "异常"
        logger.info(f"  正常样本 {i}: 标签={label_str}, 得分={score:.4f}, 置信度={confidence:.2%}")
    
    # 异常样本预测
    for i in range(min(5, len(anomaly_features))):
        label, score, confidence = rhf.predict_online(anomaly_features[i])
        label_str = "正常" if label == 1 else "异常"
        logger.info(f"  异常样本 {i}: 标签={label_str}, 得分={score:.4f}, 置信度={confidence:.2%}")
    
    # 批量预测
    logger.info("\n批量预测测试:")
    X_test = np.vstack([normal_features[:10], anomaly_features[:10]])
    y_test = np.array([1] * 10 + [-1] * 10)
    
    predictions, scores = rhf.predict_batch_online(X_test)
    
    correct = np.sum(predictions == y_test)
    total = len(y_test)
    logger.info(f"  批量预测准确率: {correct}/{total} = {correct/total:.2%}")
    
    return True


def test_hdbscan_clusterer(config):
    """测试HDBSCAN聚类器"""
    logger.info("\n" + "=" * 60)
    logger.info("测试2: HDBSCAN自适应聚类器")
    logger.info("=" * 60)
    
    from models.hdbscan_clusterer import HDBSCANClusterer
    
    # 生成数据
    np.random.seed(42)
    
    # 生成3个簇
    cluster1 = np.random.normal(0, 0.5, (50, 8))
    cluster2 = np.random.normal(5, 0.5, (40, 8))
    cluster3 = np.random.normal(10, 0.5, (30, 8))
    
    # 异常点
    outliers = np.array([
        [50] + [-10] * 7,
        [-50] + [20] * 7,
    ])
    
    X = np.vstack([cluster1, cluster2, cluster3, outliers])
    
    # 初始化聚类器
    clusterer = HDBSCANClusterer(config)
    
    # 聚类
    logger.info("执行HDBSCAN聚类...")
    labels, probabilities, is_outlier = clusterer.fit_predict(X)
    
    n_clusters = len(set(labels[labels != -1]))
    n_outliers = np.sum(labels == -1)
    
    logger.info(f"聚类结果: {n_clusters} 个簇, {n_outliers} 个异常点")
    
    # 统计每个簇的大小
    unique_labels = set(labels)
    for label in sorted(unique_labels):
        count = np.sum(labels == label)
        if label == -1:
            logger.info(f"  簇 [异常点]: {count} 个样本")
        else:
            logger.info(f"  簇 {label}: {count} 个样本")
    
    # 自动调参（如果有hdbscan库）
    logger.info("\n测试自动调参...")
    try:
        tune_result = clusterer.auto_tune_parameters(X, min_cluster_size_range=[3, 5, 10])
        logger.info(f"自动调参结果:")
        logger.info(f"  最佳参数: {tune_result['best_params']}")
        logger.info(f"  最佳轮廓系数: {tune_result['best_score']:.4f}")
    except Exception as e:
        logger.info(f"自动调参跳过: {e}")
    
    return True


def test_anomaly_explainer(config):
    """测试异常解释模块"""
    logger.info("\n" + "=" * 60)
    logger.info("测试3: 异常解释模块 (关键特征链)")
    logger.info("=" * 60)
    
    from models.anomaly_explainer import AnomalyExplainer
    
    # 生成数据
    normal_features, anomaly_features, feature_names = generate_test_data(n_normal=200, n_anomalies=50)
    
    # 初始化解释器
    explainer = AnomalyExplainer(config)
    
    # 拟合正常数据分布
    explainer.fit(normal_features, feature_names)
    logger.info(f"解释器拟合完成，特征数量: {len(feature_names)}")
    
    # 解释异常样本
    logger.info("\n异常解释测试:")
    
    for i in range(min(3, len(anomaly_features))):
        # 解释单个异常
        explanation = explainer.explain_anomaly(
            anomaly_features[i],
            feature_names,
            anomaly_score=0.9
        )
        
        logger.info(f"\n异常样本 {i}:")
        logger.info(f"  整体严重程度: {explanation['severity']:.2f}")
        logger.info(f"  异常类型: {explanation['anomaly_type']}")
        
        # 特征链
        feature_chain = explanation.get('feature_chain')
        if feature_chain:
            logger.info(f"  特征链: {feature_chain['human_readable']}")
            logger.info(f"  链严重程度: {feature_chain['chain_severity']:.2f}")
        
        # 关键特征
        logger.info(f"  关键特征:")
        for j, feat in enumerate(explanation['top_features'][:3]):
            change_dir = "升高" if feat['change_direction'] == 'increase' else "降低"
            logger.info(f"    {j+1}. {feat['feature_name']}: {change_dir} {feat['deviation_score']:.2f}倍, "
                       f"z-score={feat['z_score']:.2f}")
    
    # 获取人类可读的解释
    logger.info("\n人类可读解释示例:")
    readable = explainer.get_human_readable()
    logger.info(f"  {readable}")
    
    return True


def test_incremental_detector(config):
    """测试增量式检测器"""
    logger.info("\n" + "=" * 60)
    logger.info("测试4: 增量式检测器 (Incremental Detector)")
    logger.info("=" * 60)
    
    from models.incremental_detector import IncrementalDetector
    
    # 生成数据
    normal_features, anomaly_features, feature_names = generate_test_data(
        n_normal=200, n_anomalies=50
    )
    
    # 初始化检测器
    detector = IncrementalDetector(config)
    
    # 初始化（使用正常样本）
    detector.initialize(normal_features, feature_names)
    model_info = detector.random_hash_forest.get_model_info()
    logger.info(f"检测器初始化完成，已处理样本数: {detector.samples_processed}")
    logger.info(f"随机哈希森林状态: 已训练={model_info['is_trained']}, 阈值={model_info['current_threshold']:.4f}")
    
    # 模拟流式处理
    logger.info("\n模拟流式处理:")
    
    # 创建混合数据流：先正常，再异常，再正常
    stream_data = np.vstack([
        normal_features[:50],    # 50个正常
        anomaly_features[:20],   # 20个异常
        normal_features[50:70],  # 20个正常
    ])
    stream_labels = np.array([1] * 50 + [-1] * 20 + [1] * 20)
    
    results = []
    offline_clustering_count = 0
    
    for i in range(len(stream_data)):
        # 在线处理
        result = detector.process_online(
            stream_data[i],
            update_history=(stream_labels[i] == 1)  # 只更新正常样本到历史
        )
        
        results.append(result)
        
        # 检查是否触发了离线聚类
        if 'offline_result' in result:
            offline_clustering_count += 1
            offline = result['offline_result']
            logger.info(f"\n  [离线聚类触发] 索引 {i}:")
            logger.info(f"    聚类数量: {offline['n_clusters']}")
            logger.info(f"    异常数量: {offline['n_anomalies']}")
            logger.info(f"    候选集大小: {offline['candidate_count']}")
    
    # 统计结果
    logger.info("\n流式处理统计:")
    labels_detected = [r['label'] for r in results]
    
    # 统计各标签数量
    n_normal = sum(1 for l in labels_detected if l == 1)
    n_candidate = sum(1 for l in labels_detected if l == 0)
    n_anomaly = sum(1 for l in labels_detected if l == -1)
    
    logger.info(f"  检测为正常: {n_normal}")
    logger.info(f"  检测为候选: {n_candidate}")
    logger.info(f"  检测为异常: {n_anomaly}")
    logger.info(f"  离线聚类触发次数: {offline_clustering_count}")
    
    # 准确性评估（简单版）
    # 候选和异常都视为检测到潜在异常
    true_positives = 0
    false_positives = 0
    
    for i, (detected, true) in enumerate(zip(labels_detected, stream_labels)):
        if true == -1:  # 实际异常
            if detected in [-1, 0]:
                true_positives += 1
        else:  # 实际正常
            if detected in [-1, 0]:
                false_positives += 1
    
    total_anomalies = np.sum(stream_labels == -1)
    total_normals = np.sum(stream_labels == 1)
    
    if total_anomalies > 0:
        recall = true_positives / total_anomalies
        logger.info(f"\n  异常召回率: {recall:.2%} ({true_positives}/{total_anomalies})")
    
    if total_normals > 0:
        fpr = false_positives / total_normals
        logger.info(f"  假阳性率: {fpr:.2%} ({false_positives}/{total_normals})")
    
    return True


def test_comparison_framework(config):
    """测试对比评估框架"""
    logger.info("\n" + "=" * 60)
    logger.info("测试5: 对比评估框架 (Comparison Framework)")
    logger.info("=" * 60)
    
    from models.comparison_framework import ComparisonFramework
    
    # 生成数据
    normal_features, anomaly_features, feature_names = generate_test_data(
        n_normal=300, n_anomalies=100
    )
    
    # 初始化框架
    framework = ComparisonFramework(config)
    
    # 生成攻击场景
    logger.info("生成攻击场景...")
    scenarios = framework.generate_attack_scenarios(
        normal_features, feature_names, n_anomalies_per_scenario=30
    )
    
    logger.info(f"生成了 {len(scenarios)} 个攻击场景:")
    for s in scenarios:
        logger.info(f"  - {s.name}: {s.description}")
    
    # 运行对比评估
    logger.info("\n运行对比评估...")
    results = framework.run_comparison(normal_features, feature_names)
    
    # 生成报告
    logger.info("\n" + "=" * 60)
    logger.info("评估报告")
    logger.info("=" * 60)
    
    report = framework.generate_report(results)
    print(report)
    
    return True


def main():
    """主函数"""
    logger.info("=" * 70)
    logger.info("增量式两级检测系统测试")
    logger.info("随机哈希森林 + HDBSCAN + 异常解释模块")
    logger.info("=" * 70)
    
    # 加载配置
    config = load_config()
    logger.info(f"配置加载成功")
    
    # 运行所有测试
    tests_passed = 0
    tests_total = 5
    
    try:
        test_random_hash_forest(config)
        tests_passed += 1
    except Exception as e:
        logger.error(f"测试1失败: {e}", exc_info=True)
    
    try:
        test_hdbscan_clusterer(config)
        tests_passed += 1
    except Exception as e:
        logger.error(f"测试2失败: {e}", exc_info=True)
    
    try:
        test_anomaly_explainer(config)
        tests_passed += 1
    except Exception as e:
        logger.error(f"测试3失败: {e}", exc_info=True)
    
    try:
        test_incremental_detector(config)
        tests_passed += 1
    except Exception as e:
        logger.error(f"测试4失败: {e}", exc_info=True)
    
    try:
        test_comparison_framework(config)
        tests_passed += 1
    except Exception as e:
        logger.error(f"测试5失败: {e}", exc_info=True)
    
    # 总结
    logger.info("\n" + "=" * 70)
    logger.info(f"测试完成: {tests_passed}/{tests_total} 测试通过")
    logger.info("=" * 70)
    
    if tests_passed == tests_total:
        logger.info("所有测试通过!")
    else:
        logger.warning(f"有 {tests_total - tests_passed} 个测试失败")


if __name__ == '__main__':
    main()
