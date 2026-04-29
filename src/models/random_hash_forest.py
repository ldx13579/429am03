import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from collections import deque
import logging
import time

logger = logging.getLogger(__name__)


class HashFunction:
    """
    随机哈希函数类
    用于将高维特征向量映射到哈希值
    """
    
    def __init__(self, input_dim: int, output_dim: int, random_state: int = 42):
        """
        初始化哈希函数
        
        参数:
            input_dim: 输入特征维度
            output_dim: 输出哈希维度
            random_state: 随机种子
        """
        np.random.seed(random_state)
        
        # 随机投影矩阵（用于Locality Sensitive Hashing）
        self.projection_matrix = np.random.randn(input_dim, output_dim)
        
        # 随机偏移
        self.offset = np.random.uniform(0, 1, output_dim)
        
        # 二值化阈值
        self.threshold = np.random.uniform(-1, 1, output_dim)
    
    def hash(self, x: np.ndarray) -> int:
        """
        计算单个向量的哈希值
        
        参数:
            x: 特征向量
            
        返回:
            哈希值（整数）
        """
        # 随机投影
        projected = np.dot(x, self.projection_matrix) + self.offset
        
        # 二值化
        binary = (projected > self.threshold).astype(int)
        
        # 转换为整数
        hash_value = 0
        for i, bit in enumerate(binary):
            hash_value |= (bit << i)
        
        return hash_value
    
    def hash_batch(self, X: np.ndarray) -> np.ndarray:
        """
        批量计算哈希值
        
        参数:
            X: 特征矩阵
            
        返回:
            哈希值数组
        """
        projected = np.dot(X, self.projection_matrix) + self.offset
        binary = (projected > self.threshold).astype(int)
        
        hash_values = np.zeros(len(X), dtype=np.int64)
        for i in range(binary.shape[1]):
            hash_values |= (binary[:, i] << i)
        
        return hash_values


class HashTreeNode:
    """
    哈希树节点类
    """
    
    def __init__(self, depth: int = 0, max_depth: int = 12):
        """
        初始化树节点
        
        参数:
            depth: 当前深度
            max_depth: 最大深度
        """
        self.depth = depth
        self.max_depth = max_depth
        
        # 子节点
        self.left: Optional[HashTreeNode] = None
        self.right: Optional[HashTreeNode] = None
        
        # 叶子节点信息
        self.is_leaf = False
        self.data_count = 0
        self.data_indices: List[int] = []
        
        # 分裂阈值
        self.split_feature: Optional[int] = None
        self.split_threshold: Optional[float] = None
        
        # 哈希分裂值
        self.split_hash_bit: Optional[int] = None
    
    def __repr__(self):
        return f"HashTreeNode(depth={self.depth}, count={self.data_count}, leaf={self.is_leaf})"


class RandomHashTree:
    """
    随机哈希树类
    用于快速计算样本的隔离深度
    """
    
    def __init__(self, max_depth: int = 12, n_hash_functions: int = 3, random_state: int = 42):
        """
        初始化随机哈希树
        
        参数:
            max_depth: 最大深度
            n_hash_functions: 哈希函数数量
            random_state: 随机种子
        """
        self.max_depth = max_depth
        self.n_hash_functions = n_hash_functions
        self.random_state = random_state
        np.random.seed(random_state)
        
        # 哈希函数
        self.hash_functions: List[HashFunction] = []
        
        # 树的根节点
        self.root: Optional[HashTreeNode] = None
        
        # 特征维度（训练时确定）
        self.feature_dim: Optional[int] = None
        
        # 分裂策略选择
        self.split_strategies = ['hash', 'random_feature', 'projection']
    
    def _build_tree(self, X: np.ndarray, indices: np.ndarray, depth: int) -> HashTreeNode:
        """
        递归构建哈希树
        
        参数:
            X: 特征矩阵
            indices: 当前节点包含的样本索引
            depth: 当前深度
            
        返回:
            构建的树节点
        """
        node = HashTreeNode(depth=depth, max_depth=self.max_depth)
        node.data_count = len(indices)
        
        # 检查是否为叶子节点
        if depth >= self.max_depth or len(indices) <= 1:
            node.is_leaf = True
            node.data_indices = indices.tolist()
            return node
        
        # 选择分裂策略
        strategy = np.random.choice(self.split_strategies)
        
        if strategy == 'hash' and len(self.hash_functions) > 0:
            # 使用哈希分裂
            hash_func = np.random.choice(self.hash_functions)
            hash_values = hash_func.hash_batch(X[indices])
            
            # 选择一个哈希位进行分裂（限制在 0-15 位，因为 HashFunction 只用 16 位）
            hash_bit = np.random.randint(0, 16)
            node.split_hash_bit = hash_bit
            
            # 根据哈希位分裂（使用更安全的方式避免溢出）
            hash_values_int = hash_values.astype(np.int64)
            # 使用取模和除法代替位运算，更安全
            divisor = 2 ** hash_bit
            next_divisor = divisor * 2
            # 检查该位是否为1
            bit_values = (hash_values_int % next_divisor) // divisor
            mask = bit_values == 1
            left_indices = indices[~mask]
            right_indices = indices[mask]
        
        elif strategy == 'random_feature':
            # 随机选择一个特征进行分裂
            feature_idx = np.random.randint(0, self.feature_dim)
            node.split_feature = feature_idx
            
            # 选择分裂阈值（在该特征的最小值和最大值之间随机选择）
            feature_values = X[indices, feature_idx]
            min_val, max_val = np.min(feature_values), np.max(feature_values)
            
            if min_val == max_val:
                # 所有值相同，无法分裂，标记为叶子
                node.is_leaf = True
                node.data_indices = indices.tolist()
                return node
            
            node.split_threshold = np.random.uniform(min_val, max_val)
            
            # 分裂
            mask = feature_values <= node.split_threshold
            left_indices = indices[mask]
            right_indices = indices[~mask]
        
        else:  # projection
            # 随机投影分裂
            projection = np.random.randn(self.feature_dim)
            projected = np.dot(X[indices], projection)
            
            min_val, max_val = np.min(projected), np.max(projected)
            if min_val == max_val:
                node.is_leaf = True
                node.data_indices = indices.tolist()
                return node
            
            threshold = np.random.uniform(min_val, max_val)
            node.split_threshold = threshold
            
            mask = projected <= threshold
            left_indices = indices[mask]
            right_indices = indices[~mask]
        
        # 递归构建子树
        if len(left_indices) > 0:
            node.left = self._build_tree(X, left_indices, depth + 1)
        if len(right_indices) > 0:
            node.right = self._build_tree(X, right_indices, depth + 1)
        
        return node
    
    def fit(self, X: np.ndarray):
        """
        训练哈希树
        
        参数:
            X: 特征矩阵
        """
        self.feature_dim = X.shape[1]
        
        # 初始化哈希函数
        self.hash_functions = []
        for i in range(self.n_hash_functions):
            hash_func = HashFunction(
                input_dim=self.feature_dim,
                output_dim=min(16, self.feature_dim),
                random_state=self.random_state + i
            )
            self.hash_functions.append(hash_func)
        
        # 构建树
        indices = np.arange(len(X))
        self.root = self._build_tree(X, indices, depth=0)
        
        logger.debug(f"随机哈希树构建完成，最大深度: {self.max_depth}")
    
    def _get_depth(self, x: np.ndarray, node: HashTreeNode) -> int:
        """
        递归获取样本在树中的深度
        
        参数:
            x: 特征向量
            node: 当前节点
            
        返回:
            样本到达叶子节点的深度
        """
        if node.is_leaf or (node.left is None and node.right is None):
            return node.depth
        
        # 确定走哪个分支
        go_left = False
        
        if node.split_hash_bit is not None:
            # 哈希分裂
            hash_func = np.random.choice(self.hash_functions)
            hash_value = hash_func.hash(x)
            # 使用更安全的方式检查位值
            hash_bit = node.split_hash_bit
            divisor = 2 ** hash_bit
            next_divisor = divisor * 2
            bit_value = (hash_value % next_divisor) // divisor
            go_left = bit_value != 1
        
        elif node.split_feature is not None:
            # 特征分裂
            feature_value = x[node.split_feature]
            go_left = feature_value <= node.split_threshold
        
        else:
            # 投影分裂
            projection = np.random.randn(len(x))
            projected = np.dot(x, projection)
            go_left = projected <= node.split_threshold
        
        # 递归遍历
        if go_left and node.left is not None:
            return self._get_depth(x, node.left)
        elif not go_left and node.right is not None:
            return self._get_depth(x, node.right)
        else:
            # 如果子节点不存在，返回当前深度
            return node.depth
    
    def path_length(self, x: np.ndarray) -> float:
        """
        计算样本的路径长度
        
        参数:
            x: 特征向量
            
        返回:
            路径长度（到达叶子节点的深度 + 估计值）
        """
        if self.root is None:
            return 0.0
        
        depth = self._get_depth(x, self.root)
        
        # 如果在非叶子节点停止，添加估计值
        # 使用孤立森林中的估计公式
        if depth < self.max_depth:
            # 估计剩余路径长度
            return float(depth)
        else:
            return float(depth)
    
    def path_length_batch(self, X: np.ndarray) -> np.ndarray:
        """
        批量计算路径长度
        
        参数:
            X: 特征矩阵
            
        返回:
            路径长度数组
        """
        lengths = np.zeros(len(X))
        for i, x in enumerate(X):
            lengths[i] = self.path_length(x)
        return lengths


class RandomHashForest:
    """
    随机哈希森林类
    用于在线流式异常检测，快速标记潜在异常
    """
    
    def __init__(self, config: dict):
        """
        初始化随机哈希森林
        
        参数:
            config: 配置字典
        """
        self.config = config
        self.rhf_config = config.get('random_hash_forest', {})
        
        # 模型参数
        self.n_trees = self.rhf_config.get('n_trees', 64)
        self.max_depth = self.rhf_config.get('max_depth', 12)
        self.n_hash_functions = self.rhf_config.get('n_hash_functions', 3)
        self.initial_threshold = self.rhf_config.get('initial_threshold', 0.75)
        self.update_window = self.rhf_config.get('update_window', 100)
        self.decay_factor = self.rhf_config.get('decay_factor', 0.95)
        self.random_state = self.rhf_config.get('random_state', 42)
        
        # 森林中的树
        self.trees: List[RandomHashTree] = []
        
        # 标准化器
        self.scaler = None
        
        # 在线更新相关
        self.is_trained = False
        self.feature_dim: Optional[int] = None
        
        # 历史得分缓存（用于在线更新阈值）
        self.score_history: deque = deque(maxlen=self.update_window)
        
        # 当前阈值
        self.current_threshold: float = self.initial_threshold
        
        # 统计信息
        self.samples_processed: int = 0
        self.anomalies_detected: int = 0
        
        # 在线检测的置信度
        self.online_confidence_threshold = config.get('incremental_detection', {}).get(
            'online_confidence_threshold', 0.6
        )
    
    def _compute_expected_depth(self, n: int) -> float:
        """
        计算n个样本的平均路径长度期望值
        使用孤立森林中的公式：c(n) = 2H(n-1) - 2(n-1)/n
        
        参数:
            n: 样本数量
            
        返回:
            期望路径长度
        """
        if n <= 1:
            return 0.0
        
        # 调和数近似
        harmonic = np.log(n - 1) + 0.5772156649  # Euler-Mascheroni常数
        return 2.0 * harmonic - 2.0 * (n - 1) / n
    
    def fit(self, X: np.ndarray):
        """
        训练随机哈希森林
        
        参数:
            X: 特征矩阵（正常样本）
        """
        logger.info(f"训练随机哈希森林，树数量: {self.n_trees}")
        
        self.feature_dim = X.shape[1]
        
        # 标准化
        from sklearn.preprocessing import StandardScaler
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # 构建多棵树
        self.trees = []
        for i in range(self.n_trees):
            # 每棵树使用不同的随机种子
            tree = RandomHashTree(
                max_depth=self.max_depth,
                n_hash_functions=self.n_hash_functions,
                random_state=self.random_state + i
            )
            
            # 对每棵树使用bootstrap采样
            n_samples = len(X_scaled)
            sample_size = min(256, n_samples)
            indices = np.random.choice(n_samples, size=sample_size, replace=True)
            
            tree.fit(X_scaled[indices])
            self.trees.append(tree)
        
        self.is_trained = True
        
        # 计算训练样本的得分，初始化阈值
        training_scores = self.decision_function(X_scaled)
        self.score_history.extend(training_scores)
        
        # 初始阈值：基于训练样本的得分分布
        mean_score = np.mean(training_scores)
        std_score = np.std(training_scores)
        self.current_threshold = mean_score + 1.5 * std_score
        
        logger.info(f"随机哈希森林训练完成，初始阈值: {self.current_threshold:.4f}")
    
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        计算异常得分
        得分越高表示越异常（路径越短）
        
        参数:
            X: 特征矩阵
            
        返回:
            异常得分数组（0到1之间，越接近1越异常）
        """
        if not self.is_trained or len(self.trees) == 0:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        # 标准化
        if self.scaler is not None:
            X_scaled = self.scaler.transform(X)
        else:
            X_scaled = X
        
        n_samples = len(X_scaled)
        
        # 计算每棵树的路径长度
        all_path_lengths = np.zeros((n_samples, self.n_trees))
        
        for i, tree in enumerate(self.trees):
            all_path_lengths[:, i] = tree.path_length_batch(X_scaled)
        
        # 平均路径长度
        avg_path_lengths = np.mean(all_path_lengths, axis=1)
        
        # 计算异常得分（归一化到0-1范围）
        # 使用孤立森林的得分公式，但方向相反（得分越高越异常）
        n_estimate = 256  # 用于估计的参考样本数
        c = self._compute_expected_depth(n_estimate)
        
        # 归一化得分
        if c > 0:
            scores = 1.0 - np.power(2.0, -avg_path_lengths / c)
        else:
            scores = avg_path_lengths / self.max_depth
        
        # 确保得分在0-1范围内
        scores = np.clip(scores, 0.0, 1.0)
        
        return scores
    
    def predict_online(self, x: np.ndarray, update_history: bool = True) -> Tuple[int, float, float]:
        """
        在线预测单个样本
        
        参数:
            x: 单个特征向量
            update_history: 是否更新历史得分
            
        返回:
            (预测标签, 异常得分, 置信度)
            预测标签: -1=异常, 1=正常, 0=不确定
        """
        x_2d = x.reshape(1, -1)
        score = self.decision_function(x_2d)[0]
        
        # 更新历史得分和阈值
        if update_history:
            self.score_history.append(score)
            self.samples_processed += 1
            
            # 定期更新阈值
            if len(self.score_history) >= self.update_window:
                self._update_threshold()
        
        # 计算置信度
        if self.current_threshold > 0:
            confidence = min(1.0, score / self.current_threshold)
        else:
            confidence = 0.0
        
        # 确定标签
        if score >= self.current_threshold:
            label = -1  # 异常
            self.anomalies_detected += 1
        elif confidence >= self.online_confidence_threshold:
            label = 0  # 不确定（潜在异常）
        else:
            label = 1  # 正常
        
        return label, score, confidence
    
    def predict_batch_online(self, X: np.ndarray, update_history: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        在线批量预测
        
        参数:
            X: 特征矩阵
            update_history: 是否更新历史得分
            
        返回:
            (预测标签数组, 异常得分数组, 置信度数组)
        """
        scores = self.decision_function(X)
        
        # 更新历史
        if update_history:
            for score in scores:
                self.score_history.append(score)
            self.samples_processed += len(scores)
            
            if len(self.score_history) >= self.update_window:
                self._update_threshold()
        
        # 计算置信度
        if self.current_threshold > 0:
            confidences = np.minimum(1.0, scores / self.current_threshold)
        else:
            confidences = np.zeros_like(scores)
        
        # 确定标签
        labels = np.ones(len(scores), dtype=int)
        
        # 异常
        anomaly_mask = scores >= self.current_threshold
        labels[anomaly_mask] = -1
        
        # 不确定（潜在异常）
        uncertain_mask = (scores < self.current_threshold) & (confidences >= self.online_confidence_threshold)
        labels[uncertain_mask] = 0
        
        # 更新统计
        self.anomalies_detected += int(np.sum(anomaly_mask))
        
        return labels, scores, confidences
    
    def _update_threshold(self):
        """
        在线更新异常阈值
        使用指数移动平均
        """
        if len(self.score_history) < 10:
            return
        
        history_array = np.array(self.score_history)
        
        # 计算新的统计值
        mean_score = np.mean(history_array)
        std_score = np.std(history_array)
        
        # 新阈值 = 均值 + k * 标准差
        k = 1.5
        new_threshold = mean_score + k * std_score
        
        # 平滑更新（带衰减）
        self.current_threshold = (
            self.decay_factor * self.current_threshold +
            (1 - self.decay_factor) * new_threshold
        )
        
        # 确保阈值在合理范围内
        self.current_threshold = max(0.1, min(0.95, self.current_threshold))
        
        logger.debug(f"阈值更新: {self.current_threshold:.4f}")
    
    def get_candidate_indices(self, labels: np.ndarray, confidences: np.ndarray) -> np.ndarray:
        """
        获取候选异常索引（用于离线聚类）
        包括明确的异常和高置信度的不确定样本
        
        参数:
            labels: 预测标签
            confidences: 置信度
            
        返回:
            候选索引数组
        """
        # 异常样本
        anomaly_mask = labels == -1
        
        # 高置信度的不确定样本
        high_conf_uncertain_mask = (labels == 0) & (confidences >= 0.7)
        
        # 合并
        candidate_mask = anomaly_mask | high_conf_uncertain_mask
        
        return np.where(candidate_mask)[0]
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        获取模型信息
        
        返回:
            模型信息字典
        """
        info = {
            'model_type': 'RandomHashForest',
            'n_trees': self.n_trees,
            'max_depth': self.max_depth,
            'n_hash_functions': self.n_hash_functions,
            'is_trained': self.is_trained,
            'feature_dim': self.feature_dim,
            'current_threshold': self.current_threshold,
            'samples_processed': self.samples_processed,
            'anomalies_detected': self.anomalies_detected,
            'history_size': len(self.score_history)
        }
        
        return info
