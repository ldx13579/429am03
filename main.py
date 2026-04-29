#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
孤立森林-DBSCAN串联异常检测系统
用于服务器日志异常自动发现

功能：
1. 无监督抽取系统调用序列
2. 提取统计特征（频率、熵、转移概率、时间间隔）
3. 孤立森林快速定位异常点
4. DBSCAN二次聚类发现未定义故障模式
5. 自适应阈值策略
6. 与kNN、单类SVM对比
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd

# 添加src目录到路径
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from utils.config_loader import load_config
from data.data_processor import DataProcessor
from features.feature_extractor import FeatureExtractor
from models.isolation_forest_detector import IsolationForestDetector
from models.dbscan_clusterer import DBSCANClusterer
from models.comparison_models import ModelComparison, KNNAnomalyDetector, OneClassSVMDetector

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class AnomalyDetectionPipeline:
    """
    异常检测流水线类
    整合所有模块实现完整的异常检测流程
    """
    
    def __init__(self, config: Dict):
        """
        初始化检测流水线
        
        参数:
            config: 配置字典
        """
        self.config = config
        
        # 初始化各模块
        self.data_processor = DataProcessor(config)
        self.feature_extractor = FeatureExtractor(config)
        self.iforest_detector = IsolationForestDetector(config)
        self.dbscan_clusterer = DBSCANClusterer(config)
        self.model_comparison = ModelComparison(config)
        
        # 中间结果
        self.sequences = None
        self.time_sequences = None
        self.windows = None
        self.features = None
        self.feature_names = None
        self.anomaly_indices = None
        self.anomaly_scores = None
        self.cluster_labels = None
        self.cluster_info = None
        
    def load_and_process_data(self, input_file: str = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        加载并预处理数据
        
        参数:
            input_file: 输入文件路径（可选）
            
        返回:
            系统调用序列和时间间隔序列
        """
        logger.info("=== 数据处理阶段 ===")
        
        if input_file:
            # 从文件加载原始数据
            df = self.data_processor.load_data(input_file)
            df = self.data_processor.preprocess_system_calls(df)
            self.sequences, self.time_sequences = self.data_processor.extract_sequences(df)
        else:
            # 生成模拟数据（用于演示）
            logger.info("生成模拟数据...")
            self.sequences, self.time_sequences = self._generate_mock_data()
        
        # 提取窗口
        self.windows = self.data_processor.sliding_window_features(
            self.sequences, self.time_sequences
        )
        
        logger.info(f"数据处理完成，共 {len(self.windows)} 个窗口")
        return self.sequences, self.time_sequences
    
    def _generate_mock_data(self, n_sequences: int = 100, 
                            sequence_length: int = 100,
                            n_syscalls: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成模拟系统调用数据
        
        参数:
            n_sequences: 序列数量
            sequence_length: 序列长度
            n_syscalls: 系统调用类型数量
            
        返回:
            模拟的系统调用序列和时间间隔序列
        """
        np.random.seed(42)
        
        # 正常系统调用分布（模拟常见调用）
        normal_probs = np.zeros(n_syscalls)
        # 前10个是常见调用
        normal_probs[:10] = [0.15, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05, 0.05, 0.04, 0.03]
        # 其余是少见调用
        remaining = 1.0 - normal_probs.sum()
        normal_probs[10:] = remaining / (n_syscalls - 10)
        
        # 生成序列
        sequences = []
        time_sequences = []
        
        for _ in range(n_sequences):
            # 正常系统调用
            seq = np.random.choice(n_syscalls, size=sequence_length, p=normal_probs)
            
            # 时间间隔（正常情况下相对均匀）
            time_seq = np.random.exponential(scale=1.0, size=sequence_length)
            
            # 注入一些异常模式
            if np.random.random() < 0.2:  # 20%的序列包含异常
                # 异常模式1：罕见系统调用集中出现
                start = np.random.randint(0, sequence_length - 20)
                # 注入罕见调用（40-49）
                seq[start:start+15] = np.random.choice(range(40, 50), size=15)
                # 异常时间间隔
                time_seq[start:start+15] = np.random.exponential(scale=5.0, size=15)
            
            sequences.append(seq)
            time_sequences.append(time_seq)
        
        return np.array(sequences), np.array(time_sequences)
    
    def extract_features(self) -> np.ndarray:
        """
        从窗口中提取特征
        
        返回:
            特征矩阵
        """
        logger.info("=== 特征提取阶段 ===")
        
        if self.windows is None:
            raise ValueError("请先加载并处理数据")
        
        # 提取特征
        self.features, self.feature_names = self.feature_extractor.extract_features_from_windows(
            self.windows
        )
        
        # 归一化特征
        self.features = self.feature_extractor.normalize_features(self.features, fit=True)
        
        logger.info(f"特征提取完成，特征维度: {self.features.shape}")
        return self.features
    
    def detect_anomalies(self, contamination: float = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        使用孤立森林检测异常
        
        参数:
            contamination: 污染参数（可选，覆盖配置）
            
        返回:
            异常索引和异常得分
        """
        logger.info("=== 孤立森林异常检测阶段 ===")
        
        if self.features is None:
            raise ValueError("请先提取特征")
        
        # 动态调整污染参数
        if contamination is not None:
            self.iforest_detector.set_contamination(contamination)
        
        # 训练模型
        self.iforest_detector.fit(self.features)
        
        # 检测异常
        self.anomaly_indices, self.anomaly_scores = self.iforest_detector.get_anomaly_indices(
            self.features
        )
        
        logger.info(f"检测到 {len(self.anomaly_indices)} 个异常点")
        return self.anomaly_indices, self.anomaly_scores
    
    def cluster_anomalies(self, auto_tune: bool = True) -> Tuple[np.ndarray, Dict]:
        """
        使用DBSCAN对异常进行二次聚类
        
        参数:
            auto_tune: 是否自动调参
            
        返回:
            聚类标签和聚类信息
        """
        logger.info("=== DBSCAN二次聚类阶段 ===")
        
        if self.anomaly_indices is None or len(self.anomaly_indices) == 0:
            logger.warning("没有检测到异常点，跳过聚类")
            self.cluster_labels = np.array([])
            self.cluster_info = {}
            return self.cluster_labels, self.cluster_info
        
        # 提取异常特征
        anomaly_features = self.features[self.anomaly_indices]
        anomaly_windows = [self.windows[i] for i in self.anomaly_indices]
        
        logger.info(f"对 {len(anomaly_features)} 个异常样本进行聚类")
        
        # 聚类
        if auto_tune:
            self.cluster_labels = self.dbscan_clusterer.auto_tune_and_cluster(anomaly_features)
        else:
            self.cluster_labels = self.dbscan_clusterer.fit_predict(anomaly_features)
        
        # 获取聚类信息
        self.cluster_info = self.dbscan_clusterer.get_cluster_info(
            anomaly_features, anomaly_windows
        )
        
        # 输出聚类结果摘要
        n_clusters = self.cluster_info.get('n_clusters', 0)
        n_noise = self.cluster_info.get('n_noise', 0)
        
        logger.info(f"聚类完成: {n_clusters} 个簇，{n_noise} 个噪声点")
        
        # 输出每个簇的信息
        for cluster_name, cluster_data in self.cluster_info.get('clusters', {}).items():
            size = cluster_data.get('size', 0)
            logger.info(f"  {cluster_name}: {size} 个样本")
        
        return self.cluster_labels, self.cluster_info
    
    def compare_with_other_models(self, 
                                   attack_scenarios: Dict[str, Tuple[np.ndarray, np.ndarray]] = None) -> Dict:
        """
        与kNN和单类SVM进行对比
        
        参数:
            attack_scenarios: 攻击场景数据集（可选）
            
        返回:
            对比结果
        """
        logger.info("=== 模型对比阶段 ===")
        
        if self.features is None:
            raise ValueError("请先提取特征")
        
        # 分割数据（假设大部分是正常的）
        from sklearn.model_selection import train_test_split
        
        # 生成模拟标签（假设大部分是正常的）
        y = np.ones(len(self.features))
        if self.anomaly_indices is not None:
            y[self.anomaly_indices] = -1
        
        # 分割训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            self.features, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 只使用正常样本训练
        X_train_normal = X_train[y_train == 1]
        
        logger.info(f"训练集大小: {len(X_train_normal)} (正常样本)")
        logger.info(f"测试集大小: {len(X_test)}")
        
        # 进行对比
        results = self.model_comparison.compare_models(
            X_train_normal, X_test, y_test, attack_scenarios
        )
        
        # 输出对比结果
        logger.info("\n=== 模型对比结果 ===")
        
        main_results = results.get('main_test_set', {})
        
        for model_name, metrics in main_results.items():
            if model_name == 'prediction_time':
                continue
            
            logger.info(f"\n{model_name.upper()}:")
            logger.info(f"  准确率: {metrics.get('accuracy', 0):.4f}")
            logger.info(f"  精确率: {metrics.get('precision', 0):.4f}")
            logger.info(f"  召回率: {metrics.get('recall', 0):.4f}")
            logger.info(f"  F1分数: {metrics.get('f1_score', 0):.4f}")
        
        # 预测时间
        time_results = main_results.get('prediction_time', {})
        logger.info(f"\n预测时间:")
        for model_name, time_val in time_results.items():
            logger.info(f"  {model_name}: {time_val:.4f}秒")
        
        return results
    
    def run_full_pipeline(self, input_file: str = None, 
                          contamination: float = None,
                          auto_tune_dbscan: bool = True,
                          run_comparison: bool = True) -> Dict:
        """
        运行完整的检测流水线
        
        参数:
            input_file: 输入文件路径（可选）
            contamination: 污染参数（可选）
            auto_tune_dbscan: 是否自动调参DBSCAN
            run_comparison: 是否运行模型对比
            
        返回:
            所有结果的汇总字典
        """
        logger.info("=== 启动孤立森林-DBSCAN串联异常检测系统 ===")
        
        # 1. 数据处理
        self.load_and_process_data(input_file)
        
        # 2. 特征提取
        self.extract_features()
        
        # 3. 孤立森林异常检测
        self.detect_anomalies(contamination)
        
        # 4. DBSCAN二次聚类
        self.cluster_anomalies(auto_tune=auto_tune_dbscan)
        
        # 5. 模型对比（可选）
        comparison_results = None
        if run_comparison:
            comparison_results = self.compare_with_other_models()
        
        # 汇总结果
        results = {
            'data_info': {
                'n_sequences': len(self.sequences) if self.sequences is not None else 0,
                'n_windows': len(self.windows) if self.windows is not None else 0,
                'n_features': len(self.feature_names) if self.feature_names is not None else 0
            },
            'anomaly_detection': {
                'n_anomalies': len(self.anomaly_indices) if self.anomaly_indices is not None else 0,
                'anomaly_indices': self.anomaly_indices.tolist() if self.anomaly_indices is not None else [],
                'anomaly_scores': self.anomaly_scores.tolist() if self.anomaly_scores is not None else []
            },
            'clustering': self.cluster_info,
            'model_comparison': comparison_results
        }
        
        logger.info("=== 检测流水线执行完成 ===")
        
        return results


def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(
        description='孤立森林-DBSCAN串联异常检测系统'
    )
    
    parser.add_argument(
        '--config', '-c',
        type=str,
        default=None,
        help='配置文件路径'
    )
    
    parser.add_argument(
        '--input', '-i',
        type=str,
        default=None,
        help='输入数据文件路径（CSV格式）'
    )
    
    parser.add_argument(
        '--contamination', '-ct',
        type=float,
        default=None,
        help='孤立森林污染参数（0-0.5）'
    )
    
    parser.add_argument(
        '--no-auto-tune',
        action='store_true',
        help='禁用DBSCAN自动调参'
    )
    
    parser.add_argument(
        '--no-comparison',
        action='store_true',
        help='禁用模型对比'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='详细输出模式'
    )
    
    args = parser.parse_args()
    
    # 设置日志级别
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        # 加载配置
        config = load_config(args.config)
        
        # 创建检测流水线
        pipeline = AnomalyDetectionPipeline(config)
        
        # 运行完整流水线
        results = pipeline.run_full_pipeline(
            input_file=args.input,
            contamination=args.contamination,
            auto_tune_dbscan=not args.no_auto_tune,
            run_comparison=not args.no_comparison
        )
        
        # 输出关键结果摘要
        print("\n" + "="*50)
        print("检测结果摘要")
        print("="*50)
        
        data_info = results.get('data_info', {})
        print(f"\n数据统计:")
        print(f"  序列数量: {data_info.get('n_sequences', 0)}")
        print(f"  窗口数量: {data_info.get('n_windows', 0)}")
        print(f"  特征数量: {data_info.get('n_features', 0)}")
        
        anomaly_info = results.get('anomaly_detection', {})
        print(f"\n异常检测:")
        print(f"  检测到异常点数量: {anomaly_info.get('n_anomalies', 0)}")
        
        clustering_info = results.get('clustering', {})
        print(f"\n聚类结果:")
        print(f"  簇数量: {clustering_info.get('n_clusters', 0)}")
        print(f"  噪声点数量: {clustering_info.get('n_noise', 0)}")
        
        print("\n" + "="*50)
        
        return 0
        
    except Exception as e:
        logger.error(f"执行过程中发生错误: {e}", exc_info=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
