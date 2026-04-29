import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class IsolationForestDetector:
    """
    孤立森林异常检测类
    用于快速定位系统调用序列中的异常点
    """
    
    def __init__(self, config: dict):
        """
        初始化孤立森林检测器
        
        参数:
            config: 配置字典
        """
        self.config = config
        self.if_config = config.get('isolation_forest', {})
        self.adaptive_config = config.get('adaptive_threshold', {})
        
        # 模型参数
        self.n_estimators = self.if_config.get('n_estimators', 100)
        self.max_samples = self.if_config.get('max_samples', 256)
        self.contamination = self.if_config.get('contamination', 0.05)
        self.max_features = self.if_config.get('max_features', 1.0)
        self.bootstrap = self.if_config.get('bootstrap', False)
        self.random_state = self.if_config.get('random_state', 42)
        
        # 初始化模型
        self.model = None
        self.scaler = None
        
        # 自适应阈值相关
        self.adaptive_enabled = self.adaptive_config.get('enabled', True)
        self.threshold_multiplier = self.adaptive_config.get('initial_threshold_multiplier', 2.0)
        self.update_window_size = self.adaptive_config.get('update_window_size', 100)
        self.learning_rate = self.adaptive_config.get('learning_rate', 0.01)
        self.min_threshold = self.adaptive_config.get('min_threshold', 0.1)
        self.max_threshold = self.adaptive_config.get('max_threshold', 0.9)
        
        # 历史得分缓存
        self.score_history = []
        self.current_threshold = None
        
    def _initialize_model(self):
        """
        初始化孤立森林模型
        """
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination=self.contamination,
            max_features=self.max_features,
            bootstrap=self.bootstrap,
            random_state=self.random_state,
            n_jobs=-1
        )
        self.scaler = StandardScaler()
        
    def fit(self, X: np.ndarray):
        """
        训练孤立森林模型
        
        参数:
            X: 特征矩阵
        """
        logger.info("开始训练孤立森林模型")
        
        if self.model is None:
            self._initialize_model()
        
        # 标准化特征
        X_scaled = self.scaler.fit_transform(X)
        
        # 训练模型
        self.model.fit(X_scaled)
        
        # 计算初始阈值
        if self.adaptive_enabled:
            self._compute_initial_threshold(X_scaled)
        
        logger.info("孤立森林模型训练完成")
        
    def _compute_initial_threshold(self, X: np.ndarray):
        """
        计算初始阈值
        
        参数:
            X: 特征矩阵
        """
        # 获取训练样本的异常得分
        scores = self.model.decision_function(X)
        
        # 初始阈值：平均值 + k * 标准差
        mean_score = np.mean(scores)
        std_score = np.std(scores)
        
        self.current_threshold = mean_score - self.threshold_multiplier * std_score
        
        # 确保阈值在合理范围内
        self.current_threshold = max(self.min_threshold, min(self.max_threshold, self.current_threshold))
        
        # 初始化历史得分
        self.score_history = list(scores[-self.update_window_size:])
        
        logger.info(f"初始阈值设置为: {self.current_threshold:.4f}")
        
    def update_threshold(self, new_scores: np.ndarray):
        """
        更新自适应阈值
        
        参数:
            new_scores: 新的异常得分
        """
        if not self.adaptive_enabled or len(new_scores) == 0:
            return
        
        # 更新历史得分
        self.score_history.extend(new_scores)
        
        # 保持窗口大小
        if len(self.score_history) > self.update_window_size:
            self.score_history = self.score_history[-self.update_window_size:]
        
        # 计算新的统计值
        if len(self.score_history) >= 10:  # 至少需要10个样本
            history_array = np.array(self.score_history)
            mean_score = np.mean(history_array)
            std_score = np.std(history_array)
            
            # 计算新阈值
            new_threshold = mean_score - self.threshold_multiplier * std_score
            
            # 平滑更新
            if self.current_threshold is not None:
                self.current_threshold = (1 - self.learning_rate) * self.current_threshold + \
                                        self.learning_rate * new_threshold
            
            # 确保阈值在合理范围内
            self.current_threshold = max(self.min_threshold, min(self.max_threshold, self.current_threshold))
            
            logger.debug(f"阈值更新为: {self.current_threshold:.4f}")
            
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
    
    def predict(self, X: np.ndarray, use_adaptive: bool = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        预测异常点
        
        参数:
            X: 特征矩阵
            use_adaptive: 是否使用自适应阈值（覆盖配置）
            
        返回:
            预测标签（-1表示异常，1表示正常）和异常得分
        """
        if use_adaptive is None:
            use_adaptive = self.adaptive_enabled
        
        # 计算得分
        scores = self.decision_function(X)
        
        # 更新阈值（如果启用自适应）
        if use_adaptive:
            self.update_threshold(scores)
        
        # 确定异常点
        if use_adaptive and self.current_threshold is not None:
            # 使用自适应阈值
            predictions = np.where(scores <= self.current_threshold, -1, 1)
        else:
            # 使用模型默认的predict方法
            X_scaled = self.scaler.transform(X)
            predictions = self.model.predict(X_scaled)
        
        return predictions, scores
    
    def get_anomaly_indices(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取异常点的索引和得分
        
        参数:
            X: 特征矩阵
            
        返回:
            异常点索引数组和对应的异常得分
        """
        predictions, scores = self.predict(X)
        
        # 找到异常点的索引
        anomaly_indices = np.where(predictions == -1)[0]
        anomaly_scores = scores[anomaly_indices]
        
        logger.info(f"检测到 {len(anomaly_indices)} 个异常点")
        
        return anomaly_indices, anomaly_scores
    
    def extract_anomalies(self, X: np.ndarray, windows: List[dict]) -> Tuple[List[dict], np.ndarray, np.ndarray]:
        """
        从数据中提取异常样本
        
        参数:
            X: 特征矩阵
            windows: 原始窗口列表
            
        返回:
            异常窗口列表、异常特征矩阵、异常得分
        """
        anomaly_indices, anomaly_scores = self.get_anomaly_indices(X)
        
        if len(anomaly_indices) == 0:
            return [], np.array([]), np.array([])
        
        # 提取异常窗口和特征
        anomaly_windows = [windows[i] for i in anomaly_indices]
        anomaly_features = X[anomaly_indices]
        
        return anomaly_windows, anomaly_features, anomaly_scores
    
    def set_contamination(self, contamination: float):
        """
        动态调整污染参数
        
        参数:
            contamination: 新的污染比例（0到0.5之间）
        """
        if contamination < 0 or contamination > 0.5:
            raise ValueError("污染参数必须在0到0.5之间")
        
        self.contamination = contamination
        
        # 如果模型已存在，更新参数
        if self.model is not None:
            self.model.set_params(contamination=contamination)
        
        logger.info(f"污染参数已更新为: {contamination}")
        
    def get_model_info(self) -> Dict:
        """
        获取模型信息
        
        返回:
            模型信息字典
        """
        info = {
            'model_type': 'IsolationForest',
            'n_estimators': self.n_estimators,
            'max_samples': self.max_samples,
            'contamination': self.contamination,
            'max_features': self.max_features,
            'bootstrap': self.bootstrap,
            'random_state': self.random_state,
            'adaptive_threshold_enabled': self.adaptive_enabled,
            'current_threshold': self.current_threshold,
            'is_trained': self.model is not None
        }
        
        return info
