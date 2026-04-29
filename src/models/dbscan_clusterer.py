import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from scipy.spatial.distance import pdist, squareform
import logging
from collections import Counter

logger = logging.getLogger(__name__)


class DBSCANClusterer:
    """
    DBSCAN二次聚类类
    用于对孤立森林检测出的异常点进行二次聚类，发现未定义的故障模式
    """
    
    def __init__(self, config: dict):
        """
        初始化DBSCAN聚类器
        
        参数:
            config: 配置字典
        """
        self.config = config
        self.dbscan_config = config.get('dbscan', {})
        
        # 模型参数
        self.eps = self.dbscan_config.get('eps', 0.5)
        self.min_samples = self.dbscan_config.get('min_samples', 5)
        self.metric = self.dbscan_config.get('metric', 'euclidean')
        self.algorithm = self.dbscan_config.get('algorithm', 'auto')
        self.leaf_size = self.dbscan_config.get('leaf_size', 30)
        
        # 模型和标准化器
        self.model = None
        self.scaler = None
        
        # 聚类结果
        self.labels_ = None
        self.core_sample_indices_ = None
        self.components_ = None
        
    def _initialize_model(self, eps: float = None, min_samples: int = None):
        """
        初始化DBSCAN模型
        
        参数:
            eps: 邻域半径（覆盖配置）
            min_samples: 核心点所需的最小样本数（覆盖配置）
        """
        if eps is not None:
            self.eps = eps
        if min_samples is not None:
            self.min_samples = min_samples
        
        self.model = DBSCAN(
            eps=self.eps,
            min_samples=self.min_samples,
            metric=self.metric,
            algorithm=self.algorithm,
            leaf_size=self.leaf_size,
            n_jobs=-1
        )
        self.scaler = StandardScaler()
        
    def fit(self, X: np.ndarray, eps: float = None, min_samples: int = None):
        """
        训练DBSCAN模型
        
        参数:
            X: 特征矩阵
            eps: 邻域半径（覆盖配置）
            min_samples: 核心点所需的最小样本数（覆盖配置）
        """
        logger.info(f"开始DBSCAN聚类，样本数: {len(X)}")
        
        if len(X) < self.min_samples:
            logger.warning(f"样本数量 ({len(X)}) 小于 min_samples ({self.min_samples})，无法形成聚类")
            self.labels_ = np.full(len(X), -1)
            return
        
        # 初始化模型
        if self.model is None or eps is not None or min_samples is not None:
            self._initialize_model(eps, min_samples)
        
        # 标准化特征
        X_scaled = self.scaler.fit_transform(X)
        
        # 训练模型
        self.model.fit(X_scaled)
        
        # 保存结果
        self.labels_ = self.model.labels_
        self.core_sample_indices_ = self.model.core_sample_indices_
        self.components_ = self.model.components_
        
        # 统计聚类结果
        n_clusters = len(set(self.labels_)) - (1 if -1 in self.labels_ else 0)
        n_noise = list(self.labels_).count(-1)
        
        logger.info(f"DBSCAN聚类完成: {n_clusters} 个簇，{n_noise} 个噪声点")
        
    def fit_predict(self, X: np.ndarray, eps: float = None, min_samples: int = None) -> np.ndarray:
        """
        训练模型并预测聚类标签
        
        参数:
            X: 特征矩阵
            eps: 邻域半径
            min_samples: 核心点所需的最小样本数
            
        返回:
            聚类标签数组
        """
        self.fit(X, eps, min_samples)
        return self.labels_
    
    def find_optimal_eps(self, X: np.ndarray, k: int = None) -> float:
        """
        使用k距离法寻找最优eps值
        
        参数:
            X: 特征矩阵
            k: 邻居数量，通常为min_samples或min_samples-1
            
        返回:
            最优eps值
        """
        if k is None:
            k = self.min_samples - 1 if self.min_samples > 1 else 1
        
        logger.info(f"使用k距离法寻找最优eps，k={k}")
        
        # 标准化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 计算所有点对的距离
        distances = pdist(X_scaled, metric=self.metric)
        distance_matrix = squareform(distances)
        
        # 对每个点，找到到第k个最近邻的距离
        k_distances = []
        for i in range(len(X_scaled)):
            # 获取第i个点到所有其他点的距离
            dists = distance_matrix[i]
            # 排除自身（距离为0）并排序
            sorted_dists = np.sort(dists[dists > 0])
            # 取第k个最近邻的距离
            if len(sorted_dists) >= k:
                k_distances.append(sorted_dists[k-1])
        
        if len(k_distances) == 0:
            logger.warning("无法计算k距离，使用默认eps")
            return self.eps
        
        # 对距离进行排序
        k_distances_sorted = np.sort(k_distances)
        
        # 寻找"肘部"点（距离变化最大的点）
        if len(k_distances_sorted) > 2:
            # 计算二阶差分
            diffs = np.diff(k_distances_sorted)
            if len(diffs) > 1:
                second_diffs = np.diff(diffs)
                # 找到最大曲率点
                elbow_idx = np.argmax(second_diffs) + 1
                optimal_eps = k_distances_sorted[elbow_idx]
            else:
                # 如果数据点太少，使用中位数
                optimal_eps = np.median(k_distances_sorted)
        else:
            optimal_eps = np.median(k_distances_sorted)
        
        logger.info(f"找到最优eps: {optimal_eps:.4f}")
        
        return optimal_eps
    
    def auto_tune_and_cluster(self, X: np.ndarray) -> np.ndarray:
        """
        自动调参并聚类
        
        参数:
            X: 特征矩阵
            
        返回:
            聚类标签数组
        """
        logger.info("开始自动调参和聚类")
        
        if len(X) < 2:
            logger.warning("样本数量太少，无法聚类")
            return np.array([-1] * len(X))
        
        # 寻找最优eps
        optimal_eps = self.find_optimal_eps(X)
        
        # 尝试不同的min_samples值
        min_samples_range = [3, 5, 7, 10]
        best_labels = None
        best_score = -1
        
        for min_samples in min_samples_range:
            if min_samples > len(X):
                continue
            
            # 聚类
            self.fit(X, eps=optimal_eps, min_samples=min_samples)
            
            # 计算轮廓系数（如果有多个簇）
            n_clusters = len(set(self.labels_)) - (1 if -1 in self.labels_ else 0)
            
            if n_clusters >= 2:
                try:
                    # 只对非噪声点计算轮廓系数
                    non_noise_mask = self.labels_ != -1
                    if np.sum(non_noise_mask) >= 2:
                        X_scaled = self.scaler.transform(X)
                        score = silhouette_score(
                            X_scaled[non_noise_mask], 
                            self.labels_[non_noise_mask]
                        )
                        
                        if score > best_score:
                            best_score = score
                            best_labels = self.labels_.copy()
                except Exception as e:
                    logger.debug(f"计算轮廓系数失败: {e}")
            elif n_clusters == 1:
                # 只有一个簇，也可以接受
                if best_score == -1:
                    best_labels = self.labels_.copy()
        
        if best_labels is not None:
            self.labels_ = best_labels
            n_clusters = len(set(best_labels)) - (1 if -1 in best_labels else 0)
            logger.info(f"自动调参完成，最终聚类数: {n_clusters}")
        else:
            # 如果没有找到好的聚类，使用默认参数
            logger.warning("未找到最优参数，使用默认参数聚类")
            self.fit(X)
        
        return self.labels_
    
    def get_cluster_info(self, X: np.ndarray = None, windows: List[dict] = None) -> Dict:
        """
        获取聚类详细信息
        
        参数:
            X: 特征矩阵（可选）
            windows: 原始窗口列表（可选）
            
        返回:
            聚类信息字典
        """
        if self.labels_ is None:
            raise ValueError("尚未进行聚类，请先调用fit方法")
        
        info = {}
        
        # 基本统计
        unique_labels = set(self.labels_)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        n_noise = list(self.labels_).count(-1)
        
        info['n_clusters'] = n_clusters
        info['n_noise'] = n_noise
        info['total_samples'] = len(self.labels_)
        
        # 每个簇的详细信息
        clusters = {}
        
        for label in unique_labels:
            if label == -1:
                cluster_name = 'noise'
            else:
                cluster_name = f'cluster_{label}'
            
            mask = self.labels_ == label
            indices = np.where(mask)[0]
            
            cluster_info = {
                'label': label,
                'size': len(indices),
                'indices': indices.tolist()
            }
            
            # 如果提供了特征矩阵，计算簇的统计信息
            if X is not None:
                cluster_X = X[mask]
                cluster_info['centroid'] = np.mean(cluster_X, axis=0).tolist()
                cluster_info['std'] = np.std(cluster_X, axis=0).tolist()
                
                # 计算簇内距离
                if len(cluster_X) > 1:
                    from scipy.spatial.distance import pdist
                    intra_distances = pdist(cluster_X, metric=self.metric)
                    cluster_info['intra_distance_mean'] = np.mean(intra_distances)
                    cluster_info['intra_distance_std'] = np.std(intra_distances)
            
            # 如果提供了窗口信息，分析系统调用模式
            if windows is not None:
                cluster_windows = [windows[i] for i in indices]
                
                # 统计最常见的系统调用
                all_syscalls = []
                for window in cluster_windows:
                    all_syscalls.extend(window['syscalls'])
                
                syscall_counter = Counter(all_syscalls)
                cluster_info['common_syscalls'] = [
                    {'syscall': s, 'count': c, 'ratio': c / len(all_syscalls)}
                    for s, c in syscall_counter.most_common(10)
                ]
                
                # 统计时间间隔模式
                all_time_intervals = []
                for window in cluster_windows:
                    all_time_intervals.extend(window['time_intervals'])
                
                if all_time_intervals:
                    cluster_info['time_interval_stats'] = {
                        'mean': np.mean(all_time_intervals),
                        'std': np.std(all_time_intervals),
                        'median': np.median(all_time_intervals)
                    }
            
            clusters[cluster_name] = cluster_info
        
        info['clusters'] = clusters
        
        # 计算聚类质量指标（如果有多个簇且提供了X）
        if X is not None and n_clusters >= 2:
            try:
                X_scaled = self.scaler.transform(X)
                non_noise_mask = self.labels_ != -1
                
                if np.sum(non_noise_mask) >= 2:
                    non_noise_labels = self.labels_[non_noise_mask]
                    non_noise_X = X_scaled[non_noise_mask]
                    
                    # 轮廓系数
                    info['silhouette_score'] = silhouette_score(non_noise_X, non_noise_labels)
                    
                    # Calinski-Harabasz指数（越高越好）
                    info['calinski_harabasz_score'] = calinski_harabasz_score(non_noise_X, non_noise_labels)
                    
                    # Davies-Bouldin指数（越低越好）
                    info['davies_bouldin_score'] = davies_bouldin_score(non_noise_X, non_noise_labels)
            except Exception as e:
                logger.warning(f"计算聚类质量指标失败: {e}")
        
        return info
    
    def get_cluster_samples(self, cluster_label: int, windows: List[dict]) -> List[dict]:
        """
        获取指定簇的所有样本
        
        参数:
            cluster_label: 簇标签（-1表示噪声）
            windows: 原始窗口列表
            
        返回:
            该簇的窗口列表
        """
        if self.labels_ is None:
            raise ValueError("尚未进行聚类，请先调用fit方法")
        
        mask = self.labels_ == cluster_label
        indices = np.where(mask)[0]
        
        return [windows[i] for i in indices]
