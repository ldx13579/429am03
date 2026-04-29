import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from collections import deque
import logging
import time

logger = logging.getLogger(__name__)


class IncrementalDetector:
    """
    增量式两级检测器
    在线流式处理：随机哈希森林快速标记潜在异常
    离线聚类：对累积的候选集执行HDBSCAN自适应聚类
    """
    
    def __init__(self, config: dict):
        """
        初始化增量式检测器
        
        参数:
            config: 配置字典
        """
        self.config = config
        self.inc_config = config.get('incremental_detection', {})
        
        # 配置参数
        self.batch_size = self.inc_config.get('batch_size', 50)
        self.max_candidate_size = self.inc_config.get('max_candidate_size', 1000)
        self.online_confidence_threshold = self.inc_config.get('online_confidence_threshold', 0.6)
        
        # 离线触发条件
        self.offline_trigger = self.inc_config.get('offline_trigger', {})
        self.candidate_threshold = self.offline_trigger.get('candidate_threshold', 200)
        self.time_interval = self.offline_trigger.get('time_interval', 0)
        
        # 初始化各模块
        self.random_hash_forest = None
        self.hdbscan_clusterer = None
        self.anomaly_explainer = None
        self.feature_extractor = None
        
        # 候选集缓存
        self.candidate_features: List[np.ndarray] = []
        self.candidate_samples: List[Dict] = []
        self.candidate_scores: List[float] = []
        self.candidate_timestamps: List[float] = []
        
        # 检测历史
        self.detection_history: deque = deque(maxlen=1000)
        
        # 统计信息
        self.samples_processed = 0
        self.online_anomalies_detected = 0
        self.offline_clusters_found = 0
        self.last_offline_time = time.time()
        
        # 特征名称
        self.feature_names: List[str] = []
        
        # 状态标志
        self.is_initialized = False
    
    def initialize(self, 
                  normal_features: np.ndarray,
                  feature_names: List[str],
                  normal_samples: List[Dict] = None):
        """
        初始化检测器（使用正常样本训练）
        
        参数:
            normal_features: 正常样本的特征矩阵
            feature_names: 特征名称列表
            normal_samples: 原始样本列表（可选）
        """
        logger.info("初始化增量式检测器...")
        
        self.feature_names = feature_names
        
        # 初始化随机哈希森林
        from .random_hash_forest import RandomHashForest
        self.random_hash_forest = RandomHashForest(self.config)
        self.random_hash_forest.fit(normal_features)
        
        # 初始化HDBSCAN聚类器
        from .hdbscan_clusterer import HDBSCANClusterer
        self.hdbscan_clusterer = HDBSCANClusterer(self.config)
        
        # 初始化异常解释器
        from .anomaly_explainer import AnomalyExplainer
        self.anomaly_explainer = AnomalyExplainer(self.config)
        self.anomaly_explainer.update_baseline(normal_features, feature_names)
        
        self.is_initialized = True
        logger.info("增量式检测器初始化完成")
    
    def process_online(self, 
                      feature_vector: np.ndarray,
                      sample: Dict = None,
                      update_history: bool = True) -> Dict[str, Any]:
        """
        在线处理单个样本
        
        参数:
            feature_vector: 特征向量
            sample: 原始样本（可选）
            update_history: 是否更新历史
            
        返回:
            检测结果字典
        """
        if not self.is_initialized:
            raise ValueError("检测器未初始化，请先调用initialize方法")
        
        result = {
            'timestamp': time.time(),
            'sample_index': self.samples_processed,
            'is_anomaly': False,
            'is_candidate': False,
            'label': 1,  # 1=正常, 0=候选, -1=异常
            'score': 0.0,
            'confidence': 0.0,
            'explanation': None
        }
        
        # 在线检测
        label, score, confidence = self.random_hash_forest.predict_online(
            feature_vector, update_history=update_history
        )
        
        result['label'] = int(label)
        result['score'] = float(score)
        result['confidence'] = float(confidence)
        
        # 更新异常解释器
        if update_history and label == 1:
            # 只使用正常样本更新基线
            self.anomaly_explainer.update_online(feature_vector, self.feature_names)
        
        # 处理检测结果
        if label == -1:
            # 明确的异常
            result['is_anomaly'] = True
            result['is_candidate'] = True
            self.online_anomalies_detected += 1
            
            # 添加到候选集
            self._add_to_candidates(feature_vector, sample, score, result['timestamp'])
            
            # 生成解释
            if self.anomaly_explainer:
                result['explanation'] = self.anomaly_explainer.explain_anomaly(
                    feature_vector, self.feature_names, score
                )
        
        elif label == 0:
            # 候选异常（潜在异常）
            result['is_candidate'] = True
            self._add_to_candidates(feature_vector, sample, score, result['timestamp'])
        
        self.samples_processed += 1
        
        # 记录到历史
        if update_history:
            self.detection_history.append(result)
        
        # 检查是否需要触发离线聚类
        if self._should_trigger_offline():
            self._trigger_offline_clustering()
        
        return result
    
    def process_batch_online(self,
                            features: np.ndarray,
                            samples: List[Dict] = None,
                            update_history: bool = True) -> List[Dict]:
        """
        在线批量处理
        
        参数:
            features: 特征矩阵
            samples: 原始样本列表（可选）
            update_history: 是否更新历史
            
        返回:
            检测结果列表
        """
        if not self.is_initialized:
            raise ValueError("检测器未初始化，请先调用initialize方法")
        
        n_samples = len(features)
        results = []
        
        # 批量预测
        labels, scores, confidences = self.random_hash_forest.predict_batch_online(
            features, update_history=update_history
        )
        
        for i in range(n_samples):
            sample = samples[i] if samples and i < len(samples) else None
            
            result = {
                'timestamp': time.time(),
                'sample_index': self.samples_processed + i,
                'is_anomaly': labels[i] == -1,
                'is_candidate': labels[i] in [-1, 0],
                'label': int(labels[i]),
                'score': float(scores[i]),
                'confidence': float(confidences[i]),
                'explanation': None
            }
            
            # 添加到候选集
            if result['is_candidate']:
                self._add_to_candidates(features[i], sample, scores[i], result['timestamp'])
            
            # 更新统计
            if result['is_anomaly']:
                self.online_anomalies_detected += 1
            
            results.append(result)
        
        self.samples_processed += n_samples
        
        # 记录到历史
        if update_history:
            for result in results:
                self.detection_history.append(result)
        
        # 检查是否需要触发离线聚类
        if self._should_trigger_offline():
            self._trigger_offline_clustering()
        
        return results
    
    def _add_to_candidates(self,
                           feature_vector: np.ndarray,
                           sample: Dict,
                           score: float,
                           timestamp: float):
        """
        添加样本到候选集
        
        参数:
            feature_vector: 特征向量
            sample: 原始样本
            score: 异常得分
            timestamp: 时间戳
        """
        # 检查候选集大小限制
        if len(self.candidate_features) >= self.max_candidate_size:
            # 优先移除置信度最低的样本（而非简单FIFO）
            # 得分越低，置信度越低（因为score越大越异常）
            # 同时考虑时间：如果得分接近，优先移除时间最久的
            
            # 找到要移除的索引
            # 排序策略：首先按score升序（低得分在前），然后按timestamp升序（早的在前）
            indices_with_priority = sorted(
                range(len(self.candidate_features)),
                key=lambda i: (self.candidate_scores[i], self.candidate_timestamps[i])
            )
            
            # 移除优先级最低的（得分最低/时间最久）
            remove_idx = indices_with_priority[0]
            
            removed_score = self.candidate_scores[remove_idx]
            removed_age = time.time() - self.candidate_timestamps[remove_idx]
            
            self.candidate_features.pop(remove_idx)
            self.candidate_samples.pop(remove_idx)
            self.candidate_scores.pop(remove_idx)
            self.candidate_timestamps.pop(remove_idx)
            
            logger.debug(f"候选集已满，移除优先级最低的样本 (score={removed_score:.4f}, age={removed_age:.1f}s)")
        
        self.candidate_features.append(feature_vector.copy())
        self.candidate_samples.append(sample if sample else {})
        self.candidate_scores.append(score)
        self.candidate_timestamps.append(timestamp)
        
        logger.debug(f"添加候选样本，当前候选集大小: {len(self.candidate_features)}")
    
    def _should_trigger_offline(self) -> bool:
        """
        检查是否应该触发离线聚类
        
        返回:
            是否触发
        """
        # 检查候选集大小
        if len(self.candidate_features) >= self.candidate_threshold:
            logger.info(f"候选集大小达到阈值 ({len(self.candidate_features)} >= {self.candidate_threshold})，触发离线聚类")
            return True
        
        # 检查时间间隔（如果配置了）
        if self.time_interval > 0:
            current_time = time.time()
            if current_time - self.last_offline_time >= self.time_interval:
                if len(self.candidate_features) > 0:
                    logger.info(f"时间间隔达到阈值，触发离线聚类")
                    return True
        
        return False
    
    def _trigger_offline_clustering(self) -> Optional[Dict]:
        """
        触发离线聚类
        
        返回:
            聚类结果（如果有足够的样本）
        """
        if len(self.candidate_features) < self.hdbscan_clusterer.min_cluster_size:
            logger.warning(f"候选集样本不足 ({len(self.candidate_features)} < {self.hdbscan_clusterer.min_cluster_size})，跳过离线聚类")
            return None
        
        logger.info(f"开始离线聚类，候选集大小: {len(self.candidate_features)}")
        
        # 转换为numpy数组
        candidate_matrix = np.array(self.candidate_features)
        
        # 自动调参并聚类
        try:
            # 先尝试自动调参
            tune_result = self.hdbscan_clusterer.auto_tune_parameters(candidate_matrix)
            
            # 获取聚类信息
            cluster_info = self.hdbscan_clusterer.get_cluster_info(
                candidate_matrix, self.candidate_samples
            )
            
            self.offline_clusters_found = cluster_info.get('n_clusters', 0)
            
            # 生成每个簇的异常解释
            cluster_explanations = self._explain_clusters(candidate_matrix, cluster_info)
            
            # 构建结果
            result = {
                'timestamp': time.time(),
                'n_candidates': len(self.candidate_features),
                'n_clusters': cluster_info.get('n_clusters', 0),
                'n_noise': cluster_info.get('n_noise', 0),
                'cluster_info': cluster_info,
                'cluster_explanations': cluster_explanations,
                'auto_tune_result': tune_result
            }
            
            # 记录
            self.last_offline_time = time.time()
            
            logger.info(f"离线聚类完成: {result['n_clusters']} 个簇, {result['n_noise']} 个噪声点")
            
            # 只移除被聚类为簇的样本，保留噪声点继续累积
            # 噪声点可能是新的异常模式，不应该被过早清除
            labels = cluster_info.get('labels', [])
            
            if labels:
                # 找出簇内样本（label != -1）的索引
                # 这些样本被确认为已知模式，可以移除
                cluster_indices = [i for i, label in enumerate(labels) if label != -1]
                
                # 找出噪声点（label == -1）的索引
                # 这些样本保留在候选集中继续参与后续累积
                noise_indices = [i for i, label in enumerate(labels) if label == -1]
                
                if len(noise_indices) > 0:
                    logger.info(f"保留 {len(noise_indices)} 个噪声点继续参与后续候选累积")
                    
                    # 只保留噪声点
                    new_features = [self.candidate_features[i] for i in noise_indices]
                    new_samples = [self.candidate_samples[i] for i in noise_indices]
                    new_scores = [self.candidate_scores[i] for i in noise_indices]
                    new_timestamps = [self.candidate_timestamps[i] for i in noise_indices]
                    
                    self.candidate_features = new_features
                    self.candidate_samples = new_samples
                    self.candidate_scores = new_scores
                    self.candidate_timestamps = new_timestamps
                else:
                    # 没有噪声点，清空候选集
                    self._clear_candidates()
            else:
                # 无法获取标签，清空候选集
                self._clear_candidates()
            
            return result
            
        except Exception as e:
            logger.error(f"离线聚类失败: {e}")
            return None
    
    def _explain_clusters(self,
                         features: np.ndarray,
                         cluster_info: Dict) -> Dict[str, Any]:
        """
        为每个簇生成异常解释
        
        参数:
            features: 特征矩阵
            cluster_info: 聚类信息
            
        返回:
            簇解释字典
        """
        explanations = {}
        
        if not self.anomaly_explainer:
            return explanations
        
        clusters = cluster_info.get('clusters', {})
        
        for cluster_name, stats in clusters.items():
            if cluster_name == 'noise':
                continue
            
            indices = stats.get('indices', [])
            if not indices:
                continue
            
            # 获取簇内样本
            cluster_features = features[indices]
            
            # 计算簇中心
            centroid = np.mean(cluster_features, axis=0)
            
            # 生成中心样本的解释
            explanation = self.anomaly_explainer.explain_anomaly(
                centroid, self.feature_names, stats.get('avg_probability', 0.5)
            )
            
            # 分析簇内特征变化
            feature_changes = []
            for i, name in enumerate(self.feature_names):
                cluster_values = cluster_features[:, i]
                baseline_mean, baseline_std = self.anomaly_explainer.baseline_stats.get(
                    name, (0, 1)
                )
                
                if baseline_std > 0:
                    z_score = (np.mean(cluster_values) - baseline_mean) / baseline_std
                    
                    if abs(z_score) >= 2.0:
                        direction = 'increase' if z_score > 0 else 'decrease'
                        feature_changes.append({
                            'feature': name,
                            'z_score': z_score,
                            'direction': direction,
                            'cluster_mean': float(np.mean(cluster_values)),
                            'baseline_mean': baseline_mean
                        })
            
            # 排序
            feature_changes.sort(key=lambda x: abs(x['z_score']), reverse=True)
            
            explanations[cluster_name] = {
                'centroid_explanation': explanation,
                'significant_features': feature_changes[:5],
                'size': len(indices),
                'avg_probability': stats.get('avg_probability', 0)
            }
        
        return explanations
    
    def _clear_candidates(self):
        """
        清空候选集
        """
        self.candidate_features.clear()
        self.candidate_samples.clear()
        self.candidate_scores.clear()
        self.candidate_timestamps.clear()
        logger.debug("候选集已清空")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取检测统计信息
        
        返回:
            统计信息字典
        """
        return {
            'samples_processed': self.samples_processed,
            'online_anomalies_detected': self.online_anomalies_detected,
            'offline_clusters_found': self.offline_clusters_found,
            'candidate_set_size': len(self.candidate_features),
            'last_offline_time': self.last_offline_time,
            'is_initialized': self.is_initialized,
            'rhf_info': self.random_hash_forest.get_model_info() if self.random_hash_forest else None,
            'explainer_info': self.anomaly_explainer.get_model_info() if self.anomaly_explainer else None
        }
    
    def get_recent_detections(self, n: int = 10) -> List[Dict]:
        """
        获取最近的检测结果
        
        参数:
            n: 结果数量
            
        返回:
            检测结果列表
        """
        return list(self.detection_history)[-n:]
    
    def force_offline_clustering(self) -> Optional[Dict]:
        """
        强制触发离线聚类
        
        返回:
            聚类结果
        """
        if len(self.candidate_features) == 0:
            logger.warning("候选集为空，无法触发离线聚类")
            return None
        
        return self._trigger_offline_clustering()
