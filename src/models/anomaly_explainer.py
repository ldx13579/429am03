import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from collections import deque, defaultdict
import logging

logger = logging.getLogger(__name__)


class FeatureChange:
    """
    特征变化类
    存储单个特征的变化信息
    """
    
    def __init__(self, 
                 feature_name: str,
                 current_value: float,
                 baseline_mean: float,
                 baseline_std: float,
                 z_score: float,
                 direction: str = 'unknown',
                 importance_weight: float = 1.0):
        """
        初始化特征变化
        
        参数:
            feature_name: 特征名称
            current_value: 当前值
            baseline_mean: 基线均值
            baseline_std: 基线标准差
            z_score: Z分数（偏离程度
            direction: 变化方向 ('increase', 'decrease', 'unknown')
            importance_weight: 重要性权重
        """
        self.feature_name = feature_name
        self.current_value = current_value
        self.baseline_mean = baseline_mean
        self.baseline_std = baseline_std
        self.z_score = z_score
        self.direction = direction
        self.importance_weight = importance_weight
        
        # 计算加权异常分数
        self.weighted_score = abs(z_score) * importance_weight
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'feature_name': self.feature_name,
            'current_value': self.current_value,
            'baseline_mean': self.baseline_mean,
            'baseline_std': self.baseline_std,
            'z_score': self.z_score,
            'direction': self.direction,
            'importance_weight': self.importance_weight,
            'weighted_score': self.weighted_score
        }
    
    def __repr__(self):
        return (f"FeatureChange({self.feature_name}, z_score={self.z_score:.2f}, "
               f"direction={self.direction}, weight={self.importance_weight})")


class FeatureChain:
    """
    特征链类
    存储导致异常的关键特征组合
    """
    
    def __init__(self, 
                 features: List[FeatureChange],
                 chain_type: str = 'unknown',
                 confidence: float = 0.0):
        """
        初始化特征链
        
        参数:
            features: 特征变化列表
            chain_type: 链类型
            confidence: 置信度
        """
        self.features = sorted(features, key=lambda x: x.weighted_score, reverse=True)
        self.chain_type = chain_type
        self.confidence = confidence
        
        # 计算总分数
        self.total_score = sum(f.weighted_score for f in features)
    
    def get_human_readable(self) -> str:
        """
        生成人类可读的解释
        
        返回:
            解释字符串
        """
        if not self.features:
            return "No significant features identified"
        
        descriptions = []
        for feat in self.features[:3]:  # 只显示前3个最重要的
            if feat.direction == 'increase':
                desc = f"{feat.feature_name}显著升高(Z={feat.z_score:.2f})"
            elif feat.direction == 'decrease':
                desc = f"{feat.feature_name}显著降低(Z={feat.z_score:.2f})"
            else:
                desc = f"{feat.feature_name}异常(Z={feat.z_score:.2f})"
            descriptions.append(desc)
        
        return " + ".join(descriptions)
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'chain_type': self.chain_type,
            'confidence': self.confidence,
            'total_score': self.total_score,
            'chain_severity': self.total_score,
            'features': [f.to_dict() for f in self.features],
            'human_readable': self.get_human_readable()
        }
    
    def __repr__(self):
        return (f"FeatureChain(type={self.chain_type}, n_features={len(self.features)}, "
               f"score={self.total_score:.2f})")


class AnomalyExplainer:
    """
    异常解释模块
    分析异常样本，输出导致异常的关键特征链
    """
    
    # 预定义的特征链模式
    FEATURE_PATTERNS = {
        'entropy_anomaly': {
            'features': ['entropy_shannon', 'entropy_normalized', 'entropy_window_variation'],
            'description': '熵异常模式',
            'indicators': {'entropy_shannon': 'increase', 'entropy_window_variation': 'increase'}
        },
        'time_interval_anomaly': {
            'features': ['time_std', 'time_mean', 'time_change_max_abs', 'time_abnormal_ratio'],
            'description': '时间间隔异常模式',
            'indicators': {'time_std': 'increase', 'time_change_max_abs': 'increase', 'time_abnormal_ratio': 'increase'}
        },
        'frequency_anomaly': {
            'features': ['freq_diversity_ratio', 'freq_unique_count', 'freq_std'],
            'description': '频率异常模式',
            'indicators': {'freq_diversity_ratio': 'change', 'freq_unique_count': 'change'}
        },
        'transition_anomaly': {
            'features': ['trans_rare_ratio', 'trans_diversity_ratio', 'trans_std_prob'],
            'description': '转移概率异常模式',
            'indicators': {'trans_rare_ratio': 'increase', 'trans_diversity_ratio': 'change'}
        },
        'mixed_anomaly': {
            'features': ['entropy_shannon', 'time_std', 'freq_diversity_ratio'],
            'description': '混合异常模式',
            'indicators': {}
        }
    }
    
    # 特征到人类可读名称的映射
    FEATURE_NAMES = {
        'entropy_shannon': '香农熵',
        'entropy_normalized': '归一化熵',
        'entropy_window_mean': '窗口熵均值',
        'entropy_window_std': '窗口熵标准差',
        'entropy_window_max': '窗口熵最大值',
        'entropy_window_min': '窗口熵最小值',
        'entropy_window_variation': '熵变化幅度',
        
        'freq_unique_count': '唯一系统调用数',
        'freq_total_count': '总调用数',
        'freq_diversity_ratio': '调用多样性比率',
        'freq_mean': '频率均值',
        'freq_std': '频率标准差',
        'freq_max': '最大频率',
        'freq_min': '最小频率',
        'freq_median': '频率中位数',
        
        'trans_mean_prob': '平均转移概率',
        'trans_std_prob': '转移概率标准差',
        'trans_max_prob': '最大转移概率',
        'trans_min_prob': '最小转移概率',
        'trans_median_prob': '转移概率中位数',
        'trans_unique_count': '唯一转移数',
        'trans_total_count': '总转移数',
        'trans_diversity_ratio': '转移多样性比率',
        'trans_same_syscall_ratio': '相同系统调用比率',
        'trans_rare_ratio': '罕见转移比率',
        
        'time_mean': '时间间隔均值',
        'time_std': '时间间隔标准差',
        'time_max': '最大时间间隔',
        'time_min': '最小时间间隔',
        'time_median': '时间间隔中位数',
        'time_sum': '时间间隔总和',
        'time_cv': '时间间隔变异系数',
        'time_q25': '时间间隔Q25',
        'time_q75': '时间间隔Q75',
        'time_iqr': '时间间隔IQR',
        'time_change_mean': '时间间隔变化均值',
        'time_change_std': '时间间隔变化标准差',
        'time_change_max_abs': '时间间隔最大变化量',
        'time_abnormal_ratio': '异常时间间隔比率',
        'time_zero_ratio': '零时间间隔比率'
    }
    
    def __init__(self, config: dict):
        """
        初始化异常解释器
        
        参数:
            config: 配置字典
        """
        self.config = config
        self.exp_config = config.get('anomaly_explanation', {})
        
        # 配置参数
        self.top_k_features = self.exp_config.get('top_k_features', 3)
        self.change_threshold = self.exp_config.get('change_threshold', 2.0)
        self.history_window = self.exp_config.get('history_window', 50)
        self.min_chain_length = self.exp_config.get('min_chain_length', 2)
        
        # EWMA 平滑因子（越小表示历史记忆越强）
        self.ewma_alpha = self.exp_config.get('ewma_alpha', 0.05)
        
        # 特征重要性权重
        self.feature_weights = self.exp_config.get('feature_weights', {
            'entropy_shannon': 1.5,
            'entropy_window_variation': 1.3,
            'time_change_max_abs': 1.2,
            'freq_diversity_ratio': 1.1,
            'trans_rare_ratio': 1.0,
            'time_abnormal_ratio': 1.1,
            'time_std': 1.0
        })
        
        # 历史数据缓存
        self.feature_history: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=self.history_window)
        )
        
        # 基线统计（均值和标准差）
        self.baseline_stats: Dict[str, Tuple[float, float]] = {}
        
        # EWMA 状态（用于跟踪渐进变化的均值和方差）
        self.ewma_state: Dict[str, Dict[str, float]] = defaultdict(
            lambda: {'mean': 0.0, 'var': 0.0, 'count': 0}
        )
        
        # 是否已初始化 EWMA
        self.ewma_initialized: Dict[str, bool] = defaultdict(bool)
        
        # 已处理的样本数
        self.samples_processed = 0
        
        # 最后一次解释的缓存
        self._last_explanation = None
    
    def fit(self, X: np.ndarray, feature_names: List[str]):
        """
        拟合正常数据，建立基线统计
        
        参数:
            X: 正常样本特征矩阵
            feature_names: 特征名称列表
        """
        self.update_baseline(X, feature_names)
    
    def update_baseline(self, features: np.ndarray, feature_names: List[str]):
        """
        更新基线统计
        
        参数:
            features: 特征矩阵（正常样本）
            feature_names: 特征名称列表
        """
        logger.info("更新基线统计...")
        
        for i, name in enumerate(feature_names):
            column = features[:, i]
            
            # 更新历史
            for val in column:
                self.feature_history[name].append(val)
            
            # 计算统计
            mean = np.mean(column)
            std = np.std(column)
            self.baseline_stats[name] = (mean, std)
            
            # 初始化 EWMA 状态
            if len(column) > 0:
                self.ewma_state[name] = {
                    'mean': mean,
                    'var': std ** 2 if std > 0 else 1e-8,
                    'count': len(column)
                }
                self.ewma_initialized[name] = True
        
        self.samples_processed += len(features)
        logger.info(f"基线统计更新完成，{len(feature_names)} 个特征，EWMA已初始化")
    
    def update_online(self, feature_vector: np.ndarray, feature_names: List[str]):
        """
        在线更新历史数据（使用EWMA跟踪渐进变化）
        
        参数:
            feature_vector: 单个特征向量
            feature_names: 特征名称列表
        """
        for i, name in enumerate(feature_names):
            if i < len(feature_vector):
                val = feature_vector[i]
                self.feature_history[name].append(val)
                
                # 使用 EWMA 更新基线统计，使其能跟随数据的渐进变化
                if self.ewma_initialized[name]:
                    # 获取当前 EWMA 状态
                    state = self.ewma_state[name]
                    old_mean = state['mean']
                    old_var = state['var']
                    
                    # 计算新均值（EWMA）
                    alpha = self.ewma_alpha
                    new_mean = alpha * val + (1 - alpha) * old_mean
                    
                    # 计算新方差（增量式 EWMA）
                    # 使用 Welford 算法的指数加权版本
                    delta = val - old_mean
                    new_var = (1 - alpha) * (old_var + alpha * delta * delta)
                    
                    # 更新 EWMA 状态
                    state['mean'] = new_mean
                    state['var'] = new_var
                    state['count'] += 1
                    
                    # 更新基线统计（使用 EWMA 的结果）
                    new_std = np.sqrt(max(new_var, 1e-8))
                    self.baseline_stats[name] = (new_mean, new_std)
                else:
                    # EWMA 未初始化，使用滑动窗口统计作为初始值
                    if len(self.feature_history[name]) >= 10:
                        history_array = np.array(self.feature_history[name])
                        mean = np.mean(history_array)
                        std = np.std(history_array)
                        self.baseline_stats[name] = (mean, std)
                        
                        # 初始化 EWMA
                        self.ewma_state[name] = {
                            'mean': mean,
                            'var': std ** 2 if std > 0 else 1e-8,
                            'count': len(history_array)
                        }
                        self.ewma_initialized[name] = True
        
        self.samples_processed += 1
    
    def analyze_feature_changes(self, 
                              feature_vector: np.ndarray,
                              feature_names: List[str]) -> List[FeatureChange]:
        """
        分析特征变化
        
        参数:
            feature_vector: 特征向量
            feature_names: 特征名称列表
            
        返回:
            特征变化列表
        """
        changes = []
        
        for i, name in enumerate(feature_names):
            if i >= len(feature_vector):
                continue
            
            current_value = feature_vector[i]
            
            # 获取基线统计
            if name in self.baseline_stats:
                baseline_mean, baseline_std = self.baseline_stats[name]
            else:
                # 如果没有基线，使用历史数据
                if name in self.feature_history and len(self.feature_history[name]) > 0:
                    history_array = np.array(self.feature_history[name])
                    baseline_mean = np.mean(history_array)
                    baseline_std = np.std(history_array)
                else:
                    # 没有历史数据，假设为0变化
                    continue
            
            # 计算Z分数
            if baseline_std > 0:
                z_score = (current_value - baseline_mean) / baseline_std
            else:
                # 标准差为0，检查是否有变化
                if current_value != baseline_mean:
                    z_score = 3.0 if current_value > baseline_mean else -3.0
                else:
                    z_score = 0.0
            
            # 确定变化方向
            if z_score > 0.5:
                direction = 'increase'
            elif z_score < -0.5:
                direction = 'decrease'
            else:
                direction = 'stable'
            
            # 获取重要性权重
            weight = self.feature_weights.get(name, 1.0)
            
            # 只有显著变化才记录
            if abs(z_score) >= self.change_threshold or direction != 'stable':
                change = FeatureChange(
                    feature_name=self.FEATURE_NAMES.get(name, name),
                    current_value=current_value,
                    baseline_mean=baseline_mean,
                    baseline_std=baseline_std,
                    z_score=z_score,
                    direction=direction,
                    importance_weight=weight
                )
                changes.append(change)
        
        # 按加权分数排序
        changes.sort(key=lambda x: x.weighted_score, reverse=True)
        
        return changes
    
    def detect_patterns(self, changes: List[FeatureChange]) -> List[Tuple[str, float, List[FeatureChange]]]:
        """
        检测预定义的特征模式
        分数进行归一化处理，使不同模式间的得分具有可比性
        
        参数:
            changes: 特征变化列表
            
        返回:
            (模式名称, 匹配分数, 匹配的特征变化)列表
            分数范围: [0, 1]，已归一化
        """
        if not changes:
            return []
        
        # 构建变化的特征名称集合
        changed_feature_names = set()
        change_map = {c.feature_name: c for c in changes}
        
        for c in changes:
            # 使用原始特征名或翻译后的名称
            changed_feature_names.add(c.feature_name)
            # 也添加原始名称的映射
            for orig_name, translated in self.FEATURE_NAMES.items():
                if translated == c.feature_name:
                    change_map[orig_name] = c
                    break
        
        matches = []
        
        for pattern_name, pattern_info in self.FEATURE_PATTERNS.items():
            pattern_features = pattern_info['features']
            indicators = pattern_info['indicators']
            
            # 计算匹配分数
            matched_features = []
            raw_score = 0.0
            max_possible_score = 0.0  # 用于归一化
            
            for feat_name in pattern_features:
                # 检查是否有变化
                translated_name = self.FEATURE_NAMES.get(feat_name, feat_name)
                
                found_match = False
                matched_change = None
                
                if feat_name in change_map:
                    matched_change = change_map[feat_name]
                    found_match = True
                elif translated_name in change_map:
                    matched_change = change_map[translated_name]
                    found_match = True
                
                if found_match and matched_change:
                    matched_features.append(matched_change)
                    raw_score += matched_change.weighted_score
                    # 理论最大分数：假设每个特征的 weighted_score 最大为 3.0（z_score=3）
                    max_possible_score += 3.0 * matched_change.importance_weight
                else:
                    # 即使没有匹配，也计算理论最大值
                    # 使用默认权重 1.0
                    max_possible_score += 3.0 * 1.0
                
                # 检查指示符方向
                if feat_name in indicators:
                    expected_direction = indicators[feat_name]
                    
                    if found_match and matched_change:
                        if expected_direction == 'change':
                            # 任何变化都算
                            raw_score += 0.5
                            max_possible_score += 1.0
                        elif matched_change.direction == expected_direction:
                            # 方向匹配
                            raw_score += 1.0
                            max_possible_score += 1.0
                        else:
                            # 方向不匹配，但仍计入最大值
                            max_possible_score += 1.0
                    else:
                        # 即使没有匹配，也计入指示符的最大可能分数
                        max_possible_score += 1.0
            
            if matched_features:
                # 分数归一化：将原始分数转换为 [0, 1] 范围
                if max_possible_score > 0:
                    normalized_score = raw_score / max_possible_score
                else:
                    normalized_score = 0.0
                
                # 确保在 [0, 1] 范围内
                normalized_score = max(0.0, min(1.0, normalized_score))
                
                matches.append((pattern_name, normalized_score, matched_features))
        
        # 按分数排序
        matches.sort(key=lambda x: x[1], reverse=True)
        
        return matches
    
    def build_feature_chain(self, 
                            changes: List[FeatureChange],
                            pattern_matches: List[Tuple[str, float, List[FeatureChange]]]) -> Optional[FeatureChain]:
        """
        构建特征链
        
        参数:
            changes: 所有特征变化
        pattern_matches: 模式匹配结果
            
        返回:
            特征链（如果有足够的特征）
        """
        if not changes:
            return None
        
        # 选择前K个最重要的特征
        top_changes = changes[:self.top_k_features]
        
        if len(top_changes) < self.min_chain_length:
            # 特征数量不足，返回单个特征
            if top_changes:
                return FeatureChain(
                    features=top_changes,
                    chain_type='single_feature',
                    confidence=0.3
                )
            else:
                return None
        
        # 确定链类型
        chain_type = 'unknown'
        confidence = 0.0
        
        if pattern_matches:
            # 使用最匹配的模式
            best_pattern, best_score, matched_features = pattern_matches[0]
            chain_type = best_pattern
            
            # 计算置信度
            total_possible = sum(c.weighted_score for c in changes[:self.top_k_features])
            if total_possible > 0:
                confidence = best_score / total_possible
            else:
                confidence = 0.5
            
            # 使用匹配的特征构建链
            if matched_features:
                return FeatureChain(
                    features=matched_features + [c for c in top_changes if c not in matched_features],
                    chain_type=chain_type,
                    confidence=confidence
                )
        
        # 默认使用所有top特征
        return FeatureChain(
            features=top_changes,
            chain_type='mixed_anomaly',
            confidence=0.5
        )
    
    def explain_anomaly(self,
                        feature_vector: np.ndarray,
                        feature_names: List[str],
                        anomaly_score: float = 0.0) -> Dict[str, Any]:
        """
        解释单个异常
        
        参数:
            feature_vector: 特征向量
            feature_names: 特征名称列表
            anomaly_score: 异常得分（可选）
            
        返回:
            解释结果字典
        """
        # 分析特征变化
        changes = self.analyze_feature_changes(feature_vector, feature_names)
        
        # 检测模式
        pattern_matches = self.detect_patterns(changes)
        
        # 构建特征链
        feature_chain = self.build_feature_chain(changes, pattern_matches)
        
        # 生成解释
        explanation = {
            'anomaly_score': anomaly_score,
            'feature_changes': [c.to_dict() for c in changes],
            'pattern_matches': [
                {
                    'pattern_name': name,
                    'pattern_description': self.FEATURE_PATTERNS.get(name, {}).get('description', name),
                    'score': score,
                    'matched_features': [c.to_dict() for c in feats]
                }
                for name, score, feats in pattern_matches
            ],
            'feature_chain': None,
            'explanation': '未检测到显著的特征变化',
            'severity': 0.0,
            'anomaly_type': 'unknown',
            'top_features': []
        }
        
        if feature_chain:
            explanation['feature_chain'] = feature_chain.to_dict()
            explanation['explanation'] = feature_chain.get_human_readable()
            explanation['severity'] = min(1.0, feature_chain.total_score / 10.0)
            explanation['anomaly_type'] = feature_chain.chain_type
        
        # 添加严重程度和top特征
        if changes:
            total_weighted_score = sum(c.weighted_score for c in changes[:5])
            explanation['severity'] = min(1.0, total_weighted_score / 10.0)
            explanation['top_features'] = [
                {
                    'feature_name': c.feature_name,
                    'change_direction': c.direction,
                    'z_score': c.z_score,
                    'deviation_score': abs(c.z_score) * c.importance_weight
                }
                for c in changes[:5]
            ]
        
        # 缓存最后一次解释
        self._last_explanation = explanation
        
        return explanation
    
    def explain_batch(self,
                   features: np.ndarray,
                   feature_names: List[str],
                   anomaly_scores: np.ndarray = None) -> List[Dict]:
        """
        批量解释异常
        
        参数:
            features: 特征矩阵
            feature_names: 特征名称列表
            anomaly_scores: 异常得分数组（可选）
            
        返回:
            解释结果列表
        """
        explanations = []
        
        for i in range(len(features)):
            score = anomaly_scores[i] if anomaly_scores is not None else 0.0
            exp = self.explain_anomaly(features[i], feature_names, score)
            explanations.append(exp)
        
        return explanations
    
    def get_human_readable(self) -> str:
        """
        获取最后一次解释的人类可读格式
        
        返回:
            解释字符串
        """
        if self._last_explanation is None:
            return "尚未进行任何异常解释"
        
        explanation = self._last_explanation
        feature_chain = explanation.get('feature_chain')
        
        if feature_chain:
            return feature_chain.get('human_readable', explanation.get('explanation', '未知异常'))
        else:
            return explanation.get('explanation', '未检测到显著的特征变化')
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        获取模型信息
        
        返回:
            模型信息字典
        """
        info = {
            'model_type': 'AnomalyExplainer',
            'top_k_features': self.top_k_features,
            'change_threshold': self.change_threshold,
            'history_window': self.history_window,
            'min_chain_length': self.min_chain_length,
            'samples_processed': self.samples_processed,
            'n_features_with_baseline': len(self.baseline_stats),
            'feature_weights': self.feature_weights
        }
        
        return info
