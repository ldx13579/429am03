import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from collections import Counter
from scipy.stats import entropy
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import logging

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """
    特征提取类
    用于从系统调用序列中提取统计特征：频率、熵、转移概率、时间间隔
    """
    
    def __init__(self, config: dict):
        """
        初始化特征提取器
        
        参数:
            config: 配置字典
        """
        self.config = config
        self.features_config = config.get('features', {})
        self.normalization_method = self.features_config.get('normalization', 'standard')
        self.scaler = None
        
    def extract_frequency_features(self, syscalls: np.ndarray) -> Dict[str, float]:
        """
        提取频率特征
        
        参数:
            syscalls: 系统调用序列
            
        返回:
            频率特征字典
        """
        if not self.features_config.get('frequency', True):
            return {}
        
        features = {}
        total_count = len(syscalls)
        
        if total_count == 0:
            return features
        
        # 计算每个系统调用的频率
        counter = Counter(syscalls)
        unique_syscalls = len(counter)
        
        # 基础频率统计
        features['freq_unique_count'] = unique_syscalls
        features['freq_total_count'] = total_count
        features['freq_diversity_ratio'] = unique_syscalls / total_count
        
        # 频率分布统计
        frequencies = np.array(list(counter.values())) / total_count
        
        features['freq_mean'] = np.mean(frequencies)
        features['freq_std'] = np.std(frequencies)
        features['freq_max'] = np.max(frequencies)
        features['freq_min'] = np.min(frequencies)
        features['freq_median'] = np.median(frequencies)
        
        # 前N个最常见系统调用的频率
        most_common = counter.most_common(min(5, unique_syscalls))
        for i, (syscall, count) in enumerate(most_common):
            features[f'freq_top_{i+1}'] = count / total_count
        
        return features
    
    def extract_entropy_features(self, syscalls: np.ndarray) -> Dict[str, float]:
        """
        提取熵特征
        
        参数:
            syscalls: 系统调用序列
            
        返回:
            熵特征字典
        """
        if not self.features_config.get('entropy', True):
            return {}
        
        features = {}
        
        if len(syscalls) == 0:
            return features
        
        # 计算香农熵
        counter = Counter(syscalls)
        total = len(syscalls)
        unique_count = len(counter)
        
        # 处理边界情况：空序列
        if total == 0 or unique_count == 0:
            features['entropy_shannon'] = 0.0
            features['entropy_normalized'] = 0.0
            return features
        
        # 单独处理计数为1的边界情况（单个系统调用）
        if unique_count == 1:
            features['entropy_shannon'] = 0.0
            features['entropy_normalized'] = 0.0
            return features
        
        probabilities = np.array(list(counter.values())) / total
        
        # 香农熵
        shannon_entropy = entropy(probabilities, base=2)
        features['entropy_shannon'] = shannon_entropy
        
        # 归一化熵（最大熵为log2(n)）
        max_entropy = np.log2(unique_count)
        features['entropy_normalized'] = shannon_entropy / max_entropy if max_entropy > 0 else 0.0
        
        # 滑动窗口熵变化
        if len(syscalls) >= 3:
            window_entropies = []
            window_size = min(10, len(syscalls) // 3)
            
            # 确保窗口步长至少为1，避免因窗口数不足导致循环无效
            step_size = max(1, window_size // 2)
            
            # 确保有足够的窗口进行循环
            n_windows = len(syscalls) - window_size + 1
            if n_windows > 0:
                for i in range(0, n_windows, step_size):
                    window = syscalls[i:i + window_size]
                    window_counter = Counter(window)
                    window_unique = len(window_counter)
                    
                    # 处理窗口内的边界情况
                    if window_unique > 1:
                        window_probs = np.array(list(window_counter.values())) / len(window)
                        window_entropies.append(entropy(window_probs, base=2))
                    elif window_unique == 1:
                        # 窗口内只有一种系统调用，熵为0
                        window_entropies.append(0.0)
            
            if len(window_entropies) > 1:
                features['entropy_window_mean'] = np.mean(window_entropies)
                features['entropy_window_std'] = np.std(window_entropies)
                features['entropy_window_max'] = np.max(window_entropies)
                features['entropy_window_min'] = np.min(window_entropies)
                features['entropy_window_variation'] = np.max(window_entropies) - np.min(window_entropies)
        
        return features
    
    def extract_transition_probability_features(self, syscalls: np.ndarray) -> Dict[str, float]:
        """
        提取转移概率特征
        
        参数:
            syscalls: 系统调用序列
            
        返回:
            转移概率特征字典
        """
        if not self.features_config.get('transition_probability', True):
            return {}
        
        features = {}
        
        if len(syscalls) < 2:
            return features
        
        # 构建转移矩阵
        transitions = []
        for i in range(len(syscalls) - 1):
            transitions.append((syscalls[i], syscalls[i + 1]))
        
        transition_counter = Counter(transitions)
        source_counter = Counter(syscalls[:-1])
        
        # 计算转移概率
        transition_probs = {}
        for (source, target), count in transition_counter.items():
            source_count = source_counter[source]
            if source_count > 0:
                transition_probs[(source, target)] = count / source_count
        
        # 提取转移概率前先统计概率列表长度，为空时直接跳过相关特征计算
        prob_values = np.array([])
        if len(transition_probs) > 0:
            prob_values = np.array(list(transition_probs.values()))
            
            features['trans_mean_prob'] = np.mean(prob_values)
            features['trans_std_prob'] = np.std(prob_values)
            features['trans_max_prob'] = np.max(prob_values)
            features['trans_min_prob'] = np.min(prob_values)
            features['trans_median_prob'] = np.median(prob_values)
        
        # 独特转移数量
        unique_transitions = len(transition_counter)
        total_transitions = len(transitions)
        
        features['trans_unique_count'] = unique_transitions
        features['trans_total_count'] = total_transitions
        features['trans_diversity_ratio'] = unique_transitions / total_transitions if total_transitions > 0 else 0.0
        
        # 循环检测（相同系统调用连续出现）
        same_syscall_transitions = sum(1 for (s, t) in transitions if s == t)
        features['trans_same_syscall_ratio'] = same_syscall_transitions / total_transitions if total_transitions > 0 else 0.0
        
        # 罕见转移（低概率转移）
        if len(transition_probs) > 0:
            rare_transitions = sum(1 for prob in prob_values if prob < 0.1)
            features['trans_rare_ratio'] = rare_transitions / len(transition_probs)
        
        return features
    
    def extract_time_interval_features(self, time_intervals: np.ndarray) -> Dict[str, float]:
        """
        提取时间间隔特征
        
        参数:
            time_intervals: 时间间隔序列
            
        返回:
            时间间隔特征字典
        """
        if not self.features_config.get('time_interval', True):
            return {}
        
        features = {}
        n = len(time_intervals)
        
        # 时间间隔全为零时，填充默认统计值而非返回空字典
        if n == 0:
            # 空序列，填充默认值
            features['time_mean'] = 0.0
            features['time_std'] = 0.0
            features['time_max'] = 0.0
            features['time_min'] = 0.0
            features['time_median'] = 0.0
            features['time_sum'] = 0.0
            features['time_cv'] = 0.0
            features['time_q25'] = 0.0
            features['time_q75'] = 0.0
            features['time_iqr'] = 0.0
            features['time_zero_ratio'] = 0.0
            return features
        
        all_zero = np.all(time_intervals == 0)
        
        # 基本统计特征
        if all_zero:
            # 全为零，填充默认值
            features['time_mean'] = 0.0
            features['time_std'] = 0.0
            features['time_max'] = 0.0
            features['time_min'] = 0.0
            features['time_median'] = 0.0
            features['time_sum'] = 0.0
        else:
            features['time_mean'] = np.mean(time_intervals)
            features['time_std'] = np.std(time_intervals)
            features['time_max'] = np.max(time_intervals)
            features['time_min'] = np.min(time_intervals)
            features['time_median'] = np.median(time_intervals)
            features['time_sum'] = np.sum(time_intervals)
        
        # 变异系数
        if not all_zero and np.mean(time_intervals) > 0:
            features['time_cv'] = np.std(time_intervals) / np.mean(time_intervals)
        else:
            features['time_cv'] = 0.0
        
        # 百分位数
        if all_zero:
            features['time_q25'] = 0.0
            features['time_q75'] = 0.0
            features['time_iqr'] = 0.0
        else:
            features['time_q25'] = np.percentile(time_intervals, 25)
            features['time_q75'] = np.percentile(time_intervals, 75)
            features['time_iqr'] = features['time_q75'] - features['time_q25']
        
        # 时间间隔变化率
        if n >= 2:
            if all_zero:
                features['time_change_mean'] = 0.0
                features['time_change_std'] = 0.0
                features['time_change_max_abs'] = 0.0
            else:
                changes = np.diff(time_intervals)
                features['time_change_mean'] = np.mean(changes)
                features['time_change_std'] = np.std(changes)
                features['time_change_max_abs'] = np.max(np.abs(changes))
                
                # 异常时间间隔数量（超过平均值±2倍标准差）
                mean_val = np.mean(time_intervals)
                std_val = np.std(time_intervals)
                if std_val > 0:
                    abnormal_count = sum(1 for t in time_intervals 
                                         if t > mean_val + 2 * std_val or t < mean_val - 2 * std_val)
                    features['time_abnormal_ratio'] = abnormal_count / n
        
        # 零时间间隔比例（连续系统调用）
        zero_count = sum(1 for t in time_intervals if t == 0)
        features['time_zero_ratio'] = zero_count / n
        
        return features
    
    def extract_all_features(self, window: dict) -> Dict[str, float]:
        """
        从单个窗口提取所有特征
        
        参数:
            window: 包含系统调用和时间间隔的窗口字典
            
        返回:
            所有特征的合并字典
        """
        syscalls = window['syscalls']
        time_intervals = window['time_intervals']
        
        features = {}
        
        # 提取各类特征
        features.update(self.extract_frequency_features(syscalls))
        features.update(self.extract_entropy_features(syscalls))
        features.update(self.extract_transition_probability_features(syscalls))
        features.update(self.extract_time_interval_features(time_intervals))
        
        return features
    
    def extract_features_from_windows(self, windows: List[dict]) -> Tuple[np.ndarray, List[str]]:
        """
        从多个窗口提取特征
        
        参数:
            windows: 窗口列表
            
        返回:
            特征矩阵和特征名称列表
        """
        logger.info(f"开始从 {len(windows)} 个窗口提取特征")
        
        all_features = []
        feature_names = None
        
        for window in windows:
            features = self.extract_all_features(window)
            all_features.append(features)
            
            if feature_names is None:
                feature_names = list(features.keys())
        
        # 转换为矩阵
        feature_matrix = []
        for features in all_features:
            row = [features.get(name, 0.0) for name in feature_names]
            feature_matrix.append(row)
        
        feature_matrix = np.array(feature_matrix)
        
        logger.info(f"成功提取 {len(feature_names)} 个特征，共 {len(feature_matrix)} 个样本")
        
        return feature_matrix, feature_names
    
    def normalize_features(self, features: np.ndarray, fit: bool = True) -> np.ndarray:
        """
        归一化特征
        
        参数:
            features: 特征矩阵
            fit: 是否拟合新的scaler
            
        返回:
            归一化后的特征矩阵
        """
        if self.normalization_method is None:
            return features
        
        if fit:
            if self.normalization_method == 'standard':
                self.scaler = StandardScaler()
            elif self.normalization_method == 'minmax':
                self.scaler = MinMaxScaler()
            else:
                logger.warning(f"未知的归一化方法: {self.normalization_method}，不进行归一化")
                return features
            
            normalized_features = self.scaler.fit_transform(features)
        else:
            if self.scaler is None:
                logger.warning("未拟合scaler，无法进行归一化")
                return features
            normalized_features = self.scaler.transform(features)
        
        return normalized_features
