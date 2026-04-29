import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from collections import Counter
import logging

logger = logging.getLogger(__name__)

# 尝试导入hdbscan库
try:
    import hdbscan
    HDBSCAN_AVAILABLE = True
    logger.info("HDBSCAN library available")
except ImportError:
    HDBSCAN_AVAILABLE = False
    logger.warning("HDBSCAN library not available. Using fallback implementation.")


class HDBSCANClusterer:
    """
    HDBSCAN自适应聚类类
    用于对在线检测的候选异常进行离线聚类
    解决静态DBSCAN参数敏感问题
    """
    
    def __init__(self, config: dict):
        """
        初始化HDBSCAN聚类器
        
        参数:
            config: 配置字典
        """
        self.config = config
        self.hdbscan_config = config.get('hdbscan', {})
        
        # 模型参数
        self.min_samples = self.hdbscan_config.get('min_samples', 5)
        self.min_cluster_size = self.hdbscan_config.get('min_cluster_size', 3)
        self.metric = self.hdbscan_config.get('metric', 'euclidean')
        self.cluster_selection_method = self.hdbscan_config.get('cluster_selection_method', 'eom')
        self.allow_single_cluster = self.hdbscan_config.get('allow_single_cluster', False)
        self.prediction_data = self.hdbscan_config.get('prediction_data', True)
        
        # 模型和结果
        self.model = None
        self.scaler = None
        self.labels_: Optional[np.ndarray] = None
        self.probabilities_: Optional[np.ndarray] = None
        self.outlier_scores_: Optional[np.ndarray] = None
        
        # 聚类结果统计
        self.n_clusters: int = 0
        self.n_noise: int = 0
        self.cluster_stats: Dict = {}
        
        # 是否使用hdbscan库
        self.use_hdbscan_lib = HDBSCAN_AVAILABLE
    
    def _compute_mutual_reachability_distance(self, X: np.ndarray, min_samples: int) -> np.ndarray:
        """
        计算互达距离矩阵（简化版）
        
        参数:
            X: 特征矩阵
            min_samples: 最小样本数
            
        返回:
            互达距离矩阵
        """
        from scipy.spatial.distance import pdist, squareform
        
        n = len(X)
        
        # 计算成对距离
        pairwise_dist = pdist(X, metric=self.metric)
        dist_matrix = squareform(pairwise_dist)
        
        # 计算核心距离（到第min_samples个最近邻的距离）
        core_distances = np.zeros(n)
        for i in range(n):
            # 找到第min_samples个最近邻
            sorted_dists = np.sort(dist_matrix[i])
            # 排除自身（距离为0），取第min_samples-1个
            if len(sorted_dists) > min_samples:
                core_distances[i] = sorted_dists[min_samples]
            else:
                core_distances[i] = sorted_dists[-1] if len(sorted_dists) > 0 else 0.0
        
        # 计算互达距离
        mutual_reachability = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                # 互达距离 = max(核心距离i, 核心距离j, 原始距离ij)
                mr = max(core_distances[i], core_distances[j], dist_matrix[i, j])
                mutual_reachability[i, j] = mr
                mutual_reachability[j, i] = mr
        
        return mutual_reachability
    
    def _simplified_hdbscan(self, X: np.ndarray, min_cluster_size: int, 
                            min_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        简化版HDBSCAN实现
        使用层次聚类 + 动态切割的方法
        
        参数:
            X: 特征矩阵
            min_cluster_size: 最小簇大小
            min_samples: 最小样本数
            
        返回:
            (聚类标签, 概率)
        """
        from scipy.cluster.hierarchy import linkage, fcluster
        from scipy.spatial.distance import pdist
        
        n = len(X)
        
        if n < min_cluster_size:
            # 样本太少，全部标记为噪声
            return np.full(n, -1), np.zeros(n)
        
        # 计算距离
        try:
            # 尝试使用互达距离
            mr_matrix = self._compute_mutual_reachability_distance(X, min_samples)
            
            # 转换为 condensed 距离矩阵
            from scipy.spatial.distance import squareform
            condensed_mr = squareform(mr_matrix)
            
            # 层次聚类
            Z = linkage(condensed_mr, method='complete')
            
        except Exception as e:
            logger.warning(f"简化HDBSCAN互达距离计算失败，使用原始距离: {e}")
            # 降级到普通层次聚类
            condensed_dist = pdist(X, metric=self.metric)
            Z = linkage(condensed_dist, method='complete')
        
        # 尝试不同的切割阈值，寻找稳定的簇
        best_labels = np.full(n, -1)
        best_score = -1
        
        # 尝试多个距离阈值
        max_dist = np.max(Z[:, 2])
        thresholds = np.linspace(0, max_dist, 20)
        
        for threshold in thresholds:
            labels = fcluster(Z, t=threshold, criterion='distance')
            
            # 统计簇大小
            label_counts = Counter(labels)
            
            # 过滤掉小于min_cluster_size的簇
            valid_clusters = [lbl for lbl, cnt in label_counts.items() if cnt >= min_cluster_size]
            
            if len(valid_clusters) == 0:
                continue
            
            # 重新标记：有效簇从0开始，无效为-1
            new_labels = np.full(n, -1)
            cluster_id = 0
            
            for lbl in valid_clusters:
                mask = labels == lbl
                new_labels[mask] = cluster_id
                cluster_id += 1
            
            # 计算簇质量评分（基于轮廓系数的简化版本）
            n_clusters = len(valid_clusters)
            if n_clusters >= 2:
                try:
                    from sklearn.metrics import silhouette_score
                    score = silhouette_score(X, new_labels, metric=self.metric)
                except:
                    # 如果轮廓系数计算失败，使用簇数量作为评分
                    score = n_clusters / len(label_counts)
            else:
                score = 0.5  # 单个簇的情况
            
            if score > best_score:
                best_score = score
                best_labels = new_labels
        
        # 计算概率（基于到簇中心的距离）
        probabilities = np.zeros(n)
        unique_labels = set(best_labels)
        
        for label in unique_labels:
            if label == -1:
                continue
            
            mask = best_labels == label
            cluster_X = X[mask]
            
            # 计算簇中心
            centroid = np.mean(cluster_X, axis=0)
            
            # 计算到中心的距离
            from scipy.spatial.distance import cdist
            distances = cdist(cluster_X, centroid.reshape(1, -1), metric=self.metric).flatten()
            
            # 归一化为概率（距离越近概率越高）
            max_dist = np.max(distances) if len(distances) > 0 else 1.0
            if max_dist > 0:
                probs = 1.0 - (distances / max_dist)
            else:
                probs = np.ones(len(distances))
            
            probabilities[mask] = probs
        
        return best_labels, probabilities
    
    def fit(self, X: np.ndarray):
        """
        训练HDBSCAN模型
        
        参数:
            X: 特征矩阵（候选异常样本）
        """
        logger.info(f"HDBSCAN聚类开始，样本数: {len(X)}")
        
        if len(X) < self.min_cluster_size:
            logger.warning(f"样本数量 ({len(X)}) 小于 min_cluster_size ({self.min_cluster_size})")
            self.labels_ = np.full(len(X), -1)
            self.probabilities_ = np.zeros(len(X))
            self.outlier_scores_ = np.zeros(len(X))
            self.n_clusters = 0
            self.n_noise = len(X)
            return
        
        # 标准化
        from sklearn.preprocessing import StandardScaler
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        if self.use_hdbscan_lib:
            try:
                # 使用hdbscan库
                logger.info("使用HDBSCAN库进行聚类")
                
                self.model = hdbscan.HDBSCAN(
                    min_samples=self.min_samples,
                    min_cluster_size=self.min_cluster_size,
                    metric=self.metric,
                    cluster_selection_method=self.cluster_selection_method,
                    allow_single_cluster=self.allow_single_cluster,
                    prediction_data=self.prediction_data
                )
                
                self.model.fit(X_scaled)
                
                self.labels_ = self.model.labels_
                self.probabilities_ = self.model.probabilities_
                self.outlier_scores_ = self.model.outlier_scores_
                
            except Exception as e:
                logger.error(f"HDBSCAN库聚类失败，使用简化版: {e}")
                self.use_hdbscan_lib = False
                self.labels_, self.probabilities_ = self._simplified_hdbscan(
                    X_scaled, self.min_cluster_size, self.min_samples
                )
                self.outlier_scores_ = 1.0 - self.probabilities_
        else:
            # 使用简化版
            logger.info("使用简化版HDBSCAN进行聚类")
            self.labels_, self.probabilities_ = self._simplified_hdbscan(
                X_scaled, self.min_cluster_size, self.min_samples
            )
            self.outlier_scores_ = 1.0 - self.probabilities_
        
        # 统计结果
        unique_labels = set(self.labels_)
        self.n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        self.n_noise = list(self.labels_).count(-1)
        
        # 计算簇统计
        self._compute_cluster_stats(X_scaled)
        
        logger.info(f"HDBSCAN聚类完成: {self.n_clusters} 个簇，{self.n_noise} 个噪声点")
    
    def _compute_cluster_stats(self, X: np.ndarray):
        """
        计算簇的统计信息
        
        参数:
            X: 特征矩阵
        """
        self.cluster_stats = {}
        
        if self.labels_ is None:
            return
        
        unique_labels = set(self.labels_)
        
        for label in unique_labels:
            mask = self.labels_ == label
            cluster_X = X[mask]
            
            cluster_name = 'noise' if label == -1 else f'cluster_{label}'
            
            stats = {
                'label': label,
                'size': len(cluster_X),
                'indices': np.where(mask)[0].tolist()
            }
            
            if label != -1 and len(cluster_X) > 0:
                # 计算质心和标准差
                stats['centroid'] = np.mean(cluster_X, axis=0).tolist()
                stats['std'] = np.std(cluster_X, axis=0).tolist()
                
                # 计算平均概率
                if self.probabilities_ is not None:
                    stats['avg_probability'] = float(np.mean(self.probabilities_[mask]))
                
                # 计算平均异常分数
                if self.outlier_scores_ is not None:
                    stats['avg_outlier_score'] = float(np.mean(self.outlier_scores_[mask]))
                
                # 计算簇内距离
                if len(cluster_X) > 1:
                    from scipy.spatial.distance import pdist
                    intra_distances = pdist(cluster_X, metric=self.metric)
                    stats['intra_distance_mean'] = float(np.mean(intra_distances))
                    stats['intra_distance_std'] = float(np.std(intra_distances))
            
            self.cluster_stats[cluster_name] = stats
    
    def fit_predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        训练模型并返回聚类标签、概率和异常标记
        
        参数:
            X: 特征矩阵
            
        返回:
            (聚类标签数组, 概率数组, 异常点标记数组)
            聚类标签: -1表示异常/噪声，其他值表示簇
            概率数组: 每个样本属于其簇的概率
            异常点标记: 布尔数组，True表示异常点
        """
        self.fit(X)
        
        # 确定异常点（标签为-1或outlier_score较高的点）
        if self.outlier_scores_ is not None:
            # 使用outlier_score来确定异常点
            is_outlier = (self.labels_ == -1) | (self.outlier_scores_ > 0.7)
        else:
            is_outlier = self.labels_ == -1
        
        # 确保概率数组存在
        if self.probabilities_ is None:
            self.probabilities_ = np.ones(len(self.labels_), dtype=float)
        
        return self.labels_, self.probabilities_, is_outlier
    
    def get_cluster_info(self, X: np.ndarray = None, 
                         original_samples: List[Dict] = None) -> Dict[str, Any]:
        """
        获取聚类详细信息
        
        参数:
            X: 特征矩阵（可选）
            original_samples: 原始样本列表（可选，用于分析系统调用模式）
            
        返回:
            聚类信息字典
        """
        if self.labels_ is None:
            raise ValueError("尚未进行聚类，请先调用fit方法")
        
        info = {
            'n_clusters': self.n_clusters,
            'n_noise': self.n_noise,
            'total_samples': len(self.labels_),
            'clusters': self.cluster_stats,
            'labels': self.labels_.tolist(),
            'probabilities': self.probabilities_.tolist() if self.probabilities_ is not None else [],
            'outlier_scores': self.outlier_scores_.tolist() if self.outlier_scores_ is not None else []
        }
        
        # 如果提供了原始样本，分析系统调用模式
        if original_samples is not None and len(original_samples) == len(self.labels_):
            for cluster_name, stats in self.cluster_stats.items():
                if cluster_name == 'noise':
                    continue
                
                indices = stats.get('indices', [])
                cluster_samples = [original_samples[i] for i in indices]
                
                # 分析系统调用模式
                all_syscalls = []
                all_time_intervals = []
                
                for sample in cluster_samples:
                    if 'syscalls' in sample:
                        all_syscalls.extend(sample['syscalls'])
                    if 'time_intervals' in sample:
                        all_time_intervals.extend(sample['time_intervals'])
                
                # 统计常见系统调用
                if all_syscalls:
                    syscall_counter = Counter(all_syscalls)
                    stats['common_syscalls'] = [
                        {'syscall': s, 'count': c, 'ratio': c / len(all_syscalls)}
                        for s, c in syscall_counter.most_common(10)
                    ]
                
                # 统计时间间隔
                if all_time_intervals:
                    stats['time_interval_stats'] = {
                        'mean': float(np.mean(all_time_intervals)),
                        'std': float(np.std(all_time_intervals)),
                        'median': float(np.median(all_time_intervals))
                    }
        
        # 计算聚类质量指标
        if X is not None and self.n_clusters >= 2:
            try:
                from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
                
                non_noise_mask = self.labels_ != -1
                if np.sum(non_noise_mask) >= 2:
                    non_noise_labels = self.labels_[non_noise_mask]
                    non_noise_X = X[non_noise_mask]
                    
                    # 检查是否至少有2个簇
                    if len(set(non_noise_labels)) >= 2:
                        info['silhouette_score'] = float(silhouette_score(non_noise_X, non_noise_labels, metric=self.metric))
                        info['calinski_harabasz_score'] = float(calinski_harabasz_score(non_noise_X, non_noise_labels))
                        info['davies_bouldin_score'] = float(davies_bouldin_score(non_noise_X, non_noise_labels))
            except Exception as e:
                logger.warning(f"计算聚类质量指标失败: {e}")
        
        return info
    
    def auto_tune_parameters(self, X: np.ndarray, 
                            min_cluster_size_range: List[int] = None,
                            min_samples_range: List[int] = None) -> Dict[str, Any]:
        """
        自动调参寻找最优聚类参数
        
        参数:
            X: 特征矩阵
            min_cluster_size_range: 最小簇大小范围
            min_samples_range: 最小样本数范围
            
        返回:
            最优参数和结果
        """
        logger.info("开始HDBSCAN自动调参")
        
        if min_cluster_size_range is None:
            min_cluster_size_range = [2, 3, 5, 7, 10]
        
        if min_samples_range is None:
            min_samples_range = [3, 5, 7, 10]
        
        best_score = -1
        best_params = None
        best_labels = None
        best_n_clusters = 0
        
        results = []
        
        for min_cluster_size in min_cluster_size_range:
            for min_samples in min_samples_range:
                if min_samples > len(X) or min_cluster_size > len(X):
                    continue
                
                # 临时设置参数
                original_min_cluster = self.min_cluster_size
                original_min_samples = self.min_samples
                
                self.min_cluster_size = min_cluster_size
                self.min_samples = min_samples
                
                try:
                    # 聚类
                    labels = self.fit_predict(X)
                    
                    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                    
                    # 计算评分
                    score = -1
                    if n_clusters >= 2:
                        try:
                            from sklearn.metrics import silhouette_score
                            non_noise_mask = labels != -1
                            if np.sum(non_noise_mask) >= 2:
                                non_noise_labels = labels[non_noise_mask]
                                if len(set(non_noise_labels)) >= 2:
                                    score = silhouette_score(X, labels, metric=self.metric)
                        except:
                            # 使用簇数量和大小作为评分
                            label_counts = Counter(labels)
                            valid_counts = [c for l, c in label_counts.items() if l != -1 and c >= min_cluster_size]
                            if valid_counts:
                                score = len(valid_counts) / max(label_counts.values())
                    
                    results.append({
                        'min_cluster_size': min_cluster_size,
                        'min_samples': min_samples,
                        'n_clusters': n_clusters,
                        'n_noise': list(labels).count(-1),
                        'score': score
                    })
                    
                    # 更新最优
                    if score > best_score:
                        best_score = score
                        best_params = {
                            'min_cluster_size': min_cluster_size,
                            'min_samples': min_samples
                        }
                        best_labels = labels.copy()
                        best_n_clusters = n_clusters
                
                except Exception as e:
                    logger.warning(f"参数组合 (min_cluster={min_cluster_size}, min_samples={min_samples}) 失败: {e}")
                
                # 恢复原参数
                self.min_cluster_size = original_min_cluster
                self.min_samples = original_min_samples
        
        # 使用最优参数重新聚类
        if best_params is not None:
            logger.info(f"最优参数: min_cluster_size={best_params['min_cluster_size']}, "
                       f"min_samples={best_params['min_samples']}, 簇数量={best_n_clusters}, 评分={best_score:.4f}")
            
            # 使用最优参数
            self.min_cluster_size = best_params['min_cluster_size']
            self.min_samples = best_params['min_samples']
            self.fit(X)
        
        return {
            'best_params': best_params,
            'best_score': best_score,
            'best_n_clusters': best_n_clusters,
            'all_results': results
        }
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        获取模型信息
        
        返回:
            模型信息字典
        """
        info = {
            'model_type': 'HDBSCAN',
            'min_samples': self.min_samples,
            'min_cluster_size': self.min_cluster_size,
            'metric': self.metric,
            'cluster_selection_method': self.cluster_selection_method,
            'use_hdbscan_lib': self.use_hdbscan_lib,
            'n_clusters': self.n_clusters,
            'n_noise': self.n_noise
        }
        
        return info
