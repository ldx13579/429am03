import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    accuracy_score, roc_auc_score, confusion_matrix
)
from scipy.spatial.distance import mahalanobis
from collections import Counter
import logging
import time

logger = logging.getLogger(__name__)


class KNNAnomalyDetector:
    """
    k近邻异常检测类
    用于与孤立森林进行对比
    """
    
    def __init__(self, config: dict):
        """
        初始化kNN异常检测器
        
        参数:
            config: 配置字典
        """
        self.config = config
        self.knn_config = config.get('knn', {})
        
        # 模型参数
        self.n_neighbors = self.knn_config.get('n_neighbors', 5)
        self.metric = self.knn_config.get('metric', 'euclidean')
        self.algorithm = self.knn_config.get('algorithm', 'auto')
        
        # 模型和标准化器
        self.model = None
        self.scaler = None
        self.threshold = None
        
        # 训练数据
        self.X_train = None
        
    def fit(self, X: np.ndarray, threshold_percentile: float = 95):
        """
        训练kNN模型
        
        参数:
            X: 特征矩阵（正常样本）
            threshold_percentile: 阈值百分位数，用于确定异常阈值
        """
        logger.info(f"开始训练kNN模型，n_neighbors={self.n_neighbors}")
        
        # 初始化模型
        self.model = NearestNeighbors(
            n_neighbors=self.n_neighbors,
            metric=self.metric,
            algorithm=self.algorithm,
            n_jobs=-1
        )
        self.scaler = StandardScaler()
        
        # 标准化
        self.X_train = self.scaler.fit_transform(X)
        
        # 训练模型
        self.model.fit(self.X_train)
        
        # 计算阈值（基于训练样本的距离）
        distances, _ = self.model.kneighbors(self.X_train)
        avg_distances = np.mean(distances, axis=1)
        
        # 使用百分位数确定阈值
        self.threshold = np.percentile(avg_distances, threshold_percentile)
        
        logger.info(f"kNN模型训练完成，阈值设置为: {self.threshold:.4f}")
        
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        计算异常得分（平均距离，越大越异常）
        
        参数:
            X: 特征矩阵
            
        返回:
            异常得分数组
        """
        if self.model is None:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        X_scaled = self.scaler.transform(X)
        
        # 计算到训练集的k近邻距离
        distances, _ = self.model.kneighbors(X_scaled)
        
        # 平均距离作为异常得分
        avg_distances = np.mean(distances, axis=1)
        
        return avg_distances
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        预测异常点
        
        参数:
            X: 特征矩阵
            
        返回:
            预测标签（-1表示异常，1表示正常）和异常得分
        """
        scores = self.decision_function(X)
        
        # 距离大于阈值为异常
        predictions = np.where(scores > self.threshold, -1, 1)
        
        return predictions, scores
    
    def get_detection_delay(self, X: np.ndarray, y_true: np.ndarray) -> Dict:
        """
        计算检测延迟
        
        参数:
            X: 特征矩阵（按时间顺序排列）
            y_true: 真实标签（-1表示异常，1表示正常）
            
        返回:
            检测延迟统计
        """
        logger.info("计算kNN检测延迟")
        
        # 按顺序检测
        start_time = time.time()
        predictions, _ = self.predict(X)
        total_time = time.time() - start_time
        
        # 找到第一个真实异常点
        first_anomaly_idx = None
        for i, label in enumerate(y_true):
            if label == -1:
                first_anomaly_idx = i
                break
        
        # 如果没有异常点
        if first_anomaly_idx is None:
            return {
                'total_time': total_time,
                'time_per_sample': total_time / len(X) if len(X) > 0 else 0,
                'delay_samples': None,
                'delay_time': None,
                'first_anomaly_detected': False
            }
        
        # 找到第一个检测到的异常点
        first_detection_idx = None
        for i in range(first_anomaly_idx, len(predictions)):
            if predictions[i] == -1:
                first_detection_idx = i
                break
        
        # 计算延迟
        if first_detection_idx is not None:
            delay_samples = first_detection_idx - first_anomaly_idx
            # 估算时间延迟（假设每个样本处理时间均匀）
            time_per_sample = total_time / len(X)
            delay_time = delay_samples * time_per_sample
            first_anomaly_detected = True
        else:
            delay_samples = None
            delay_time = None
            first_anomaly_detected = False
        
        return {
            'total_time': total_time,
            'time_per_sample': time_per_sample,
            'delay_samples': delay_samples,
            'delay_time': delay_time,
            'first_anomaly_detected': first_anomaly_detected
        }


class OneClassSVMDetector:
    """
    单类支持向量机异常检测类
    用于与孤立森林进行对比
    """
    
    def __init__(self, config: dict):
        """
        初始化单类SVM检测器
        
        参数:
            config: 配置字典
        """
        self.config = config
        self.svm_config = config.get('one_class_svm', {})
        
        # 模型参数
        self.kernel = self.svm_config.get('kernel', 'rbf')
        self.gamma = self.svm_config.get('gamma', 'scale')
        self.nu = self.svm_config.get('nu', 0.05)
        
        # 模型和标准化器
        self.model = None
        self.scaler = None
        
    def fit(self, X: np.ndarray):
        """
        训练单类SVM模型
        
        参数:
            X: 特征矩阵（正常样本）
        """
        logger.info(f"开始训练单类SVM模型，kernel={self.kernel}, nu={self.nu}")
        
        # 初始化模型
        self.model = OneClassSVM(
            kernel=self.kernel,
            gamma=self.gamma,
            nu=self.nu
        )
        self.scaler = StandardScaler()
        
        # 标准化
        X_scaled = self.scaler.fit_transform(X)
        
        # 训练模型
        self.model.fit(X_scaled)
        
        logger.info("单类SVM模型训练完成")
        
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        计算异常得分（负值表示异常）
        
        参数:
            X: 特征矩阵
            
        返回:
            异常得分数组
        """
        if self.model is None:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        X_scaled = self.scaler.transform(X)
        scores = self.model.decision_function(X_scaled)
        
        return scores
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        预测异常点
        
        参数:
            X: 特征矩阵
            
        返回:
            预测标签（-1表示异常，1表示正常）和异常得分
        """
        scores = self.decision_function(X)
        predictions = self.model.predict(self.scaler.transform(X))
        
        return predictions, scores
    
    def get_detection_delay(self, X: np.ndarray, y_true: np.ndarray) -> Dict:
        """
        计算检测延迟
        
        参数:
            X: 特征矩阵（按时间顺序排列）
            y_true: 真实标签（-1表示异常，1表示正常）
            
        返回:
            检测延迟统计
        """
        logger.info("计算单类SVM检测延迟")
        
        # 按顺序检测
        start_time = time.time()
        predictions, _ = self.predict(X)
        total_time = time.time() - start_time
        
        # 找到第一个真实异常点
        first_anomaly_idx = None
        for i, label in enumerate(y_true):
            if label == -1:
                first_anomaly_idx = i
                break
        
        # 如果没有异常点
        if first_anomaly_idx is None:
            return {
                'total_time': total_time,
                'time_per_sample': total_time / len(X) if len(X) > 0 else 0,
                'delay_samples': None,
                'delay_time': None,
                'first_anomaly_detected': False
            }
        
        # 找到第一个检测到的异常点
        first_detection_idx = None
        for i in range(first_anomaly_idx, len(predictions)):
            if predictions[i] == -1:
                first_detection_idx = i
                break
        
        # 计算延迟
        if first_detection_idx is not None:
            delay_samples = first_detection_idx - first_anomaly_idx
            # 估算时间延迟（假设每个样本处理时间均匀）
            time_per_sample = total_time / len(X)
            delay_time = delay_samples * time_per_sample
            first_anomaly_detected = True
        else:
            delay_samples = None
            delay_time = None
            first_anomaly_detected = False
        
        return {
            'total_time': total_time,
            'time_per_sample': time_per_sample,
            'delay_samples': delay_samples,
            'delay_time': delay_time,
            'first_anomaly_detected': first_anomaly_detected
        }


class ModelComparison:
    """
    模型对比类
    用于对比孤立森林、kNN和单类SVM在不同攻击场景下的性能
    """
    
    def __init__(self, config: dict):
        """
        初始化模型对比器
        
        参数:
            config: 配置字典
        """
        self.config = config
        self.eval_config = config.get('evaluation', {})
        self.random_state = self.eval_config.get('random_state', 42)
        
    def compare_models(self, 
                       X_train: np.ndarray,  # 正常样本
                       X_test: np.ndarray,   # 包含异常的测试样本
                       y_test: np.ndarray,   # 真实标签（-1异常，1正常）
                       attack_scenarios: Dict[str, Tuple[np.ndarray, np.ndarray]] = None) -> Dict:
        """
        对比不同模型的性能
        
        参数:
            X_train: 训练集（正常样本）
            X_test: 测试集
            y_test: 测试集标签
            attack_scenarios: 不同攻击场景的数据集字典 {场景名: (X, y)}
            
        返回:
            对比结果字典
        """
        logger.info("开始模型对比")
        
        results = {}
        
        # 初始化三个模型
        from .isolation_forest_detector import IsolationForestDetector
        
        iforest = IsolationForestDetector(self.config)
        knn = KNNAnomalyDetector(self.config)
        svm = OneClassSVMDetector(self.config)
        
        # 训练模型
        logger.info("训练孤立森林模型...")
        iforest.fit(X_train)
        
        logger.info("训练kNN模型...")
        knn.fit(X_train)
        
        logger.info("训练单类SVM模型...")
        svm.fit(X_train)
        
        # 在主测试集上评估
        logger.info("在主测试集上评估模型...")
        
        # 孤立森林
        start_time = time.time()
        if_pred, if_scores = iforest.predict(X_test)
        if_time = time.time() - start_time
        
        # kNN
        start_time = time.time()
        knn_pred, knn_scores = knn.predict(X_test)
        knn_time = time.time() - start_time
        
        # 单类SVM
        start_time = time.time()
        svm_pred, svm_scores = svm.predict(X_test)
        svm_time = time.time() - start_time
        
        # 计算指标
        results['main_test_set'] = {
            'isolation_forest': self._calculate_metrics(y_test, if_pred, if_scores),
            'knn': self._calculate_metrics(y_test, knn_pred, knn_scores),
            'one_class_svm': self._calculate_metrics(y_test, svm_pred, svm_scores),
            'prediction_time': {
                'isolation_forest': if_time,
                'knn': knn_time,
                'one_class_svm': svm_time
            }
        }
        
        # 在不同攻击场景下评估
        if attack_scenarios:
            results['attack_scenarios'] = {}
            
            for scenario_name, (X_scenario, y_scenario) in attack_scenarios.items():
                logger.info(f"在攻击场景 '{scenario_name}' 上评估...")
                
                scenario_results = {}
                
                # 孤立森林
                if_pred, if_scores = iforest.predict(X_scenario)
                scenario_results['isolation_forest'] = self._calculate_metrics(
                    y_scenario, if_pred, if_scores
                )
                
                # 检测延迟
                if_delay = iforest.decision_function(X_scenario)
                # kNN
                knn_pred, knn_scores = knn.predict(X_scenario)
                scenario_results['knn'] = self._calculate_metrics(
                    y_scenario, knn_pred, knn_scores
                )
                
                # 单类SVM
                svm_pred, svm_scores = svm.predict(X_scenario)
                scenario_results['one_class_svm'] = self._calculate_metrics(
                    y_scenario, svm_pred, svm_scores
                )
                
                # 检测延迟
                scenario_results['detection_delay'] = {
                    'isolation_forest': iforest.decision_function(X_scenario),
                    'knn': knn.get_detection_delay(X_scenario, y_scenario),
                    'one_class_svm': svm.get_detection_delay(X_scenario, y_scenario)
                }
                
                results['attack_scenarios'][scenario_name] = scenario_results
        
        return results
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                          y_score: np.ndarray = None) -> Dict:
        """
        计算评估指标
        
        参数:
            y_true: 真实标签
            y_pred: 预测标签
            y_score: 预测得分（可选，用于ROC AUC）
            
        返回:
            指标字典
        """
        metrics = {}
        
        # 基础指标
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, pos_label=-1, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, pos_label=-1, zero_division=0)
        metrics['f1_score'] = f1_score(y_true, y_pred, pos_label=-1, zero_division=0)
        
        # 混淆矩阵
        cm = confusion_matrix(y_true, y_pred, labels=[-1, 1])
        metrics['confusion_matrix'] = cm.tolist()
        
        # 真阳性、假阳性等
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm[1, 1], cm[1, 0], cm[0, 1], cm[0, 0]
            metrics['true_positives'] = tp
            metrics['false_positives'] = fp
            metrics['true_negatives'] = tn
            metrics['false_negatives'] = fn
            
            # 假阳性率和真阳性率
            if tn + fp > 0:
                metrics['false_positive_rate'] = fp / (tn + fp)
            else:
                metrics['false_positive_rate'] = 0.0
                
            if tp + fn > 0:
                metrics['true_positive_rate'] = tp / (tp + fn)
            else:
                metrics['true_positive_rate'] = 0.0
        
        # ROC AUC（如果提供了得分）
        if y_score is not None:
            try:
                # 将得分转换为异常概率（需要根据模型调整）
                # 对于孤立森林和SVM，得分越低越异常
                # 对于kNN，得分越高越异常
                metrics['roc_auc'] = roc_auc_score(y_true, -y_score)
            except:
                try:
                    metrics['roc_auc'] = roc_auc_score(y_true, y_score)
                except:
                    metrics['roc_auc'] = None
        
        return metrics
