import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict
import logging
import time
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class DetectionMetrics:
    """检测指标数据类"""
    # 基础指标
    true_positives: int = 0
    false_positives: int = 0
    true_negatives: int = 0
    false_negatives: int = 0
    
    # 派生指标
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    false_positive_rate: float = 0.0
    accuracy: float = 0.0
    
    # 延迟指标
    detection_delays: List[float] = field(default_factory=list)
    avg_detection_delay: float = 0.0
    median_detection_delay: float = 0.0
    max_detection_delay: float = 0.0
    
    # 时间指标
    inference_time_per_sample: float = 0.0
    total_inference_time: float = 0.0
    
    def compute_derived_metrics(self):
        """计算派生指标"""
        total = self.true_positives + self.false_positives + self.true_negatives + self.false_negatives
        
        # 精确率
        if self.true_positives + self.false_positives > 0:
            self.precision = self.true_positives / (self.true_positives + self.false_positives)
        else:
            self.precision = 0.0
        
        # 召回率
        if self.true_positives + self.false_negatives > 0:
            self.recall = self.true_positives / (self.true_positives + self.false_negatives)
        else:
            self.recall = 0.0
        
        # F1分数
        if self.precision + self.recall > 0:
            self.f1_score = 2 * self.precision * self.recall / (self.precision + self.recall)
        else:
            self.f1_score = 0.0
        
        # 假阳性率
        if self.false_positives + self.true_negatives > 0:
            self.false_positive_rate = self.false_positives / (self.false_positives + self.true_negatives)
        else:
            self.false_positive_rate = 0.0
        
        # 准确率
        if total > 0:
            self.accuracy = (self.true_positives + self.true_negatives) / total
        else:
            self.accuracy = 0.0
        
        # 延迟指标
        if self.detection_delays:
            self.avg_detection_delay = float(np.mean(self.detection_delays))
            self.median_detection_delay = float(np.median(self.detection_delays))
            self.max_detection_delay = float(np.max(self.detection_delays))
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'true_positives': self.true_positives,
            'false_positives': self.false_positives,
            'true_negatives': self.true_negatives,
            'false_negatives': self.false_negatives,
            'precision': self.precision,
            'recall': self.recall,
            'f1_score': self.f1_score,
            'false_positive_rate': self.false_positive_rate,
            'accuracy': self.accuracy,
            'avg_detection_delay': self.avg_detection_delay,
            'median_detection_delay': self.median_detection_delay,
            'max_detection_delay': self.max_detection_delay,
            'inference_time_per_sample': self.inference_time_per_sample,
            'total_inference_time': self.total_inference_time
        }


@dataclass
class AttackScenario:
    """攻击场景数据类"""
    name: str
    description: str
    features: np.ndarray
    labels: np.ndarray  # -1=异常, 1=正常
    feature_impacts: Dict[str, float] = field(default_factory=dict)
    anomaly_ratio: float = 0.1


class ComparisonFramework:
    """
    对比评估框架
    对比原方案（孤立森林+DBSCAN）和新方案（随机哈希森林+HDBSCAN）
    在不同攻击场景下评估检测延迟和误报率
    """
    
    def __init__(self, config: dict):
        """
        初始化对比评估框架
        
        参数:
            config: 配置字典
        """
        self.config = config
        self.eval_config = config.get('evaluation', {})
        
        # 随机种子
        self.random_state = self.eval_config.get('random_state', 42)
        np.random.seed(self.random_state)
        
        # 评估结果存储
        self.results: Dict[str, Dict[str, DetectionMetrics]] = defaultdict(dict)
        
        # 攻击场景
        self.attack_scenarios: List[AttackScenario] = []
    
    def generate_attack_scenarios(self,
                                  normal_features: np.ndarray,
                                  feature_names: List[str],
                                  n_anomalies_per_scenario: int = 50) -> List[AttackScenario]:
        """
        生成攻击场景数据
        
        参数:
            normal_features: 正常样本特征
            feature_names: 特征名称列表
            n_anomalies_per_scenario: 每个场景的异常样本数
            
        返回:
            攻击场景列表
        """
        logger.info("生成攻击场景数据...")
        
        scenarios = []
        n_normal = len(normal_features)
        n_features = normal_features.shape[1]
        
        # 场景配置（从config读取或使用默认）
        scenario_configs = self.eval_config.get('attack_scenarios', {})
        
        # 场景1: 熵异常模式（熵突变）
        if 'rare_syscall_injection' in scenario_configs:
            cfg = scenario_configs['rare_syscall_injection']
            anomalies = self._create_entropy_anomalies(
                normal_features, feature_names, n_anomalies_per_scenario
            )
            
            scenario = AttackScenario(
                name=cfg.get('name', '熵异常模式'),
                description='系统调用多样性异常，熵值突变',
                features=np.vstack([normal_features[:n_anomalies_per_scenario], anomalies]),
                labels=np.array([1] * n_anomalies_per_scenario + [-1] * n_anomalies_per_scenario),
                feature_impacts=cfg.get('feature_impact', {'entropy_shannon': 2.0}),
                anomaly_ratio=cfg.get('anomaly_ratio', 0.1)
            )
            scenarios.append(scenario)
        
        # 场景2: 时间间隔异常（调用间隔骤降/骤增）
        if 'time_interval_anomaly' in scenario_configs:
            cfg = scenario_configs['time_interval_anomaly']
            anomalies = self._create_time_anomalies(
                normal_features, feature_names, n_anomalies_per_scenario
            )
            
            scenario = AttackScenario(
                name=cfg.get('name', '时间间隔异常'),
                description='系统调用时间间隔异常，波动增大',
                features=np.vstack([normal_features[:n_anomalies_per_scenario], anomalies]),
                labels=np.array([1] * n_anomalies_per_scenario + [-1] * n_anomalies_per_scenario),
                feature_impacts=cfg.get('feature_impact', {'time_std': 2.0}),
                anomaly_ratio=cfg.get('anomaly_ratio', 0.15)
            )
            scenarios.append(scenario)
        
        # 场景3: 转移概率异常
        if 'transition_pattern_anomaly' in scenario_configs:
            cfg = scenario_configs['transition_pattern_anomaly']
            anomalies = self._create_transition_anomalies(
                normal_features, feature_names, n_anomalies_per_scenario
            )
            
            scenario = AttackScenario(
                name=cfg.get('name', '转移概率异常'),
                description='系统调用转移模式异常，罕见转移增多',
                features=np.vstack([normal_features[:n_anomalies_per_scenario], anomalies]),
                labels=np.array([1] * n_anomalies_per_scenario + [-1] * n_anomalies_per_scenario),
                feature_impacts=cfg.get('feature_impact', {'trans_rare_ratio': 2.0}),
                anomaly_ratio=cfg.get('anomaly_ratio', 0.12)
            )
            scenarios.append(scenario)
        
        # 场景4: 混合攻击
        if 'mixed_attack' in scenario_configs:
            cfg = scenario_configs['mixed_attack']
            anomalies = self._create_mixed_anomalies(
                normal_features, feature_names, n_anomalies_per_scenario
            )
            
            scenario = AttackScenario(
                name=cfg.get('name', '混合攻击'),
                description='多种异常特征组合',
                features=np.vstack([normal_features[:n_anomalies_per_scenario], anomalies]),
                labels=np.array([1] * n_anomalies_per_scenario + [-1] * n_anomalies_per_scenario),
                feature_impacts=cfg.get('feature_impact', {}),
                anomaly_ratio=cfg.get('anomaly_ratio', 0.2)
            )
            scenarios.append(scenario)
        
        self.attack_scenarios = scenarios
        logger.info(f"生成了 {len(scenarios)} 个攻击场景")
        
        return scenarios
    
    def _create_entropy_anomalies(self,
                                   normal_features: np.ndarray,
                                   feature_names: List[str],
                                   n_samples: int) -> np.ndarray:
        """
        创建熵异常样本
        
        参数:
            normal_features: 正常样本
            feature_names: 特征名称
            n_samples: 样本数量
            
        返回:
            异常样本特征矩阵
        """
        anomalies = normal_features[:n_samples].copy()
        
        # 找到熵相关特征的索引
        entropy_indices = [i for i, name in enumerate(feature_names) 
                          if 'entropy' in name.lower()]
        
        # 显著改变熵特征
        for i in range(n_samples):
            for idx in entropy_indices:
                # 随机选择增大或减小（模拟异常）
                if np.random.random() > 0.5:
                    # 增大：乘以3-5倍
                    factor = 3.0 + np.random.random() * 2.0
                    anomalies[i, idx] *= factor
                else:
                    # 减小：除以3-5倍
                    factor = 3.0 + np.random.random() * 2.0
                    anomalies[i, idx] /= factor
        
        return anomalies
    
    def _create_time_anomalies(self,
                                normal_features: np.ndarray,
                                feature_names: List[str],
                                n_samples: int) -> np.ndarray:
        """
        创建时间间隔异常样本
        """
        anomalies = normal_features[:n_samples].copy()
        
        # 找到时间相关特征的索引
        time_indices = [i for i, name in enumerate(feature_names) 
                       if 'time' in name.lower()]
        
        for i in range(n_samples):
            for idx in time_indices:
                # 时间异常：增大波动性
                # 标准差、变化量等特征显著增大
                factor = 2.0 + np.random.random() * 3.0
                anomalies[i, idx] *= factor
        
        return anomalies
    
    def _create_transition_anomalies(self,
                                      normal_features: np.ndarray,
                                      feature_names: List[str],
                                      n_samples: int) -> np.ndarray:
        """
        创建转移概率异常样本
        """
        anomalies = normal_features[:n_samples].copy()
        
        # 找到转移相关特征的索引
        trans_indices = [i for i, name in enumerate(feature_names) 
                        if 'trans' in name.lower()]
        
        for i in range(n_samples):
            for idx in trans_indices:
                # 罕见转移比率增大
                if 'rare' in feature_names[idx].lower() or 'diversity' in feature_names[idx].lower():
                    factor = 2.0 + np.random.random() * 2.0
                    anomalies[i, idx] *= factor
        
        return anomalies
    
    def _create_mixed_anomalies(self,
                                 normal_features: np.ndarray,
                                 feature_names: List[str],
                                 n_samples: int) -> np.ndarray:
        """
        创建混合异常样本
        """
        anomalies = normal_features[:n_samples].copy()
        
        # 随机选择多种特征进行异常修改
        n_features = normal_features.shape[1]
        
        for i in range(n_samples):
            # 随机选择2-4个特征进行修改
            n_modify = np.random.randint(2, min(5, n_features))
            modify_indices = np.random.choice(n_features, n_modify, replace=False)
            
            for idx in modify_indices:
                # 随机选择修改方向
                if np.random.random() > 0.5:
                    factor = 2.0 + np.random.random() * 3.0
                    anomalies[i, idx] *= factor
                else:
                    factor = 2.0 + np.random.random() * 3.0
                    anomalies[i, idx] /= factor
        
        return anomalies
    
    def evaluate_original_scheme(self,
                                  normal_features: np.ndarray,
                                  feature_names: List[str],
                                  scenario: AttackScenario) -> DetectionMetrics:
        """
        评估原方案（孤立森林 + DBSCAN）
        
        参数:
            normal_features: 正常样本（用于训练）
            feature_names: 特征名称
            scenario: 攻击场景
            
        返回:
            检测指标
        """
        logger.info(f"评估原方案 - 场景: {scenario.name}")
        
        metrics = DetectionMetrics()
        
        # 初始化孤立森林
        from .isolation_forest_detector import IsolationForestDetector
        iforest = IsolationForestDetector(self.config)
        
        # 训练（只使用正常样本）
        iforest.fit(normal_features)
        
        # 测试场景数据
        X_test = scenario.features
        y_true = scenario.labels
        
        # 测量推理时间
        start_time = time.time()
        predictions, scores = iforest.predict(X_test)
        metrics.total_inference_time = time.time() - start_time
        metrics.inference_time_per_sample = metrics.total_inference_time / len(X_test)
        
        # 计算混淆矩阵
        for pred, true in zip(predictions, y_true):
            if true == -1:  # 实际异常
                if pred == -1:
                    metrics.true_positives += 1
                else:
                    metrics.false_negatives += 1
            else:  # 实际正常
                if pred == -1:
                    metrics.false_positives += 1
                else:
                    metrics.true_negatives += 1
        
        # 计算检测延迟（模拟流式处理）
        # 找到第一个实际异常的位置
        first_anomaly_idx = None
        for i, label in enumerate(y_true):
            if label == -1:
                first_anomaly_idx = i
                break
        
        if first_anomaly_idx is not None:
            # 找到第一个检测到的异常
            first_detection_idx = None
            for i in range(first_anomaly_idx, len(predictions)):
                if predictions[i] == -1:
                    first_detection_idx = i
                    break
            
            if first_detection_idx is not None:
                # 计算延迟（样本数）
                delay_samples = first_detection_idx - first_anomaly_idx
                # 转换为时间延迟（基于推理时间）
                delay_time = delay_samples * metrics.inference_time_per_sample
                metrics.detection_delays.append(delay_time)
        
        # 计算派生指标
        metrics.compute_derived_metrics()
        
        logger.info(f"原方案 - 精确率: {metrics.precision:.4f}, 召回率: {metrics.recall:.4f}, "
                   f"F1: {metrics.f1_score:.4f}, 假阳性率: {metrics.false_positive_rate:.4f}")
        
        return metrics
    
    def evaluate_new_scheme(self,
                             normal_features: np.ndarray,
                             feature_names: List[str],
                             scenario: AttackScenario) -> DetectionMetrics:
        """
        评估新方案（随机哈希森林 + HDBSCAN）
        
        参数:
            normal_features: 正常样本（用于训练）
            feature_names: 特征名称
            scenario: 攻击场景
            
        返回:
            检测指标
        """
        logger.info(f"评估新方案 - 场景: {scenario.name}")
        
        metrics = DetectionMetrics()
        
        # 初始化增量式检测器
        from .incremental_detector import IncrementalDetector
        detector = IncrementalDetector(self.config)
        
        # 初始化（使用正常样本训练）
        detector.initialize(normal_features, feature_names)
        
        # 测试场景数据（模拟流式处理）
        X_test = scenario.features
        y_true = scenario.labels
        
        predictions = []
        scores = []
        
        # 测量推理时间
        start_time = time.time()
        
        # 模拟流式处理
        first_anomaly_idx = None
        first_detection_idx = None
        
        for i in range(len(X_test)):
            # 单个样本在线检测
            result = detector.process_online(X_test[i], update_history=(y_true[i] == 1))
            
            pred = result['label']
            score = result['score']
            
            predictions.append(pred)
            scores.append(score)
            
            # 记录第一个实际异常
            if first_anomaly_idx is None and y_true[i] == -1:
                first_anomaly_idx = i
            
            # 记录第一个检测到的异常（在实际异常之后）
            if (first_anomaly_idx is not None and 
                first_detection_idx is None and 
                pred in [-1, 0]):  # 异常或候选都算
                first_detection_idx = i
        
        metrics.total_inference_time = time.time() - start_time
        metrics.inference_time_per_sample = metrics.total_inference_time / len(X_test)
        
        # 计算混淆矩阵
        for pred, true in zip(predictions, y_true):
            # 新方案：-1=异常，0=候选，1=正常
            # 评估时将-1和0都视为检测到异常
            is_predicted_anomaly = pred in [-1, 0]
            
            if true == -1:  # 实际异常
                if is_predicted_anomaly:
                    metrics.true_positives += 1
                else:
                    metrics.false_negatives += 1
            else:  # 实际正常
                if is_predicted_anomaly:
                    metrics.false_positives += 1
                else:
                    metrics.true_negatives += 1
        
        # 计算检测延迟
        if first_anomaly_idx is not None and first_detection_idx is not None:
            delay_samples = first_detection_idx - first_anomaly_idx
            delay_time = delay_samples * metrics.inference_time_per_sample
            metrics.detection_delays.append(delay_time)
        
        # 计算派生指标
        metrics.compute_derived_metrics()
        
        logger.info(f"新方案 - 精确率: {metrics.precision:.4f}, 召回率: {metrics.recall:.4f}, "
                   f"F1: {metrics.f1_score:.4f}, 假阳性率: {metrics.false_positive_rate:.4f}")
        
        return metrics
    
    def run_comparison(self,
                       normal_features: np.ndarray,
                       feature_names: List[str]) -> Dict[str, Any]:
        """
        运行完整的对比评估
        
        参数:
            normal_features: 正常样本特征
            feature_names: 特征名称列表
            
        返回:
            对比结果字典
        """
        logger.info("开始对比评估...")
        
        # 生成攻击场景
        if not self.attack_scenarios:
            self.generate_attack_scenarios(normal_features, feature_names)
        
        results = {
            'scenarios': [],
            'summary': {
                'original_scheme': {'avg_precision': 0.0, 'avg_recall': 0.0, 
                                   'avg_f1': 0.0, 'avg_fpr': 0.0, 'avg_delay': 0.0},
                'new_scheme': {'avg_precision': 0.0, 'avg_recall': 0.0,
                              'avg_f1': 0.0, 'avg_fpr': 0.0, 'avg_delay': 0.0}
            }
        }
        
        original_metrics_list = []
        new_metrics_list = []
        
        for scenario in self.attack_scenarios:
            logger.info(f"\n{'='*60}")
            logger.info(f"场景: {scenario.name}")
            logger.info(f"{'='*60}")
            
            # 评估原方案
            original_metrics = self.evaluate_original_scheme(
                normal_features, feature_names, scenario
            )
            
            # 评估新方案
            new_metrics = self.evaluate_new_scheme(
                normal_features, feature_names, scenario
            )
            
            # 存储结果
            scenario_result = {
                'name': scenario.name,
                'description': scenario.description,
                'n_samples': len(scenario.features),
                'anomaly_ratio': scenario.anomaly_ratio,
                'original_scheme': original_metrics.to_dict(),
                'new_scheme': new_metrics.to_dict(),
                'comparison': {
                    'precision_improvement': new_metrics.precision - original_metrics.precision,
                    'recall_improvement': new_metrics.recall - original_metrics.recall,
                    'f1_improvement': new_metrics.f1_score - original_metrics.f1_score,
                    'fpr_reduction': original_metrics.false_positive_rate - new_metrics.false_positive_rate,
                    'delay_change': (new_metrics.avg_detection_delay - original_metrics.avg_detection_delay) 
                                   / original_metrics.avg_detection_delay 
                    if original_metrics.avg_detection_delay > 0 else 0.0
                }
            }
            
            results['scenarios'].append(scenario_result)
            
            # 收集用于汇总
            original_metrics_list.append(original_metrics)
            new_metrics_list.append(new_metrics)
        
        # 计算汇总指标
        if original_metrics_list:
            results['summary']['original_scheme'] = {
                'avg_precision': float(np.mean([m.precision for m in original_metrics_list])),
                'avg_recall': float(np.mean([m.recall for m in original_metrics_list])),
                'avg_f1': float(np.mean([m.f1_score for m in original_metrics_list])),
                'avg_fpr': float(np.mean([m.false_positive_rate for m in original_metrics_list])),
                'avg_delay': float(np.mean([m.avg_detection_delay for m in original_metrics_list 
                                           if m.avg_detection_delay > 0]))
            }
        
        if new_metrics_list:
            results['summary']['new_scheme'] = {
                'avg_precision': float(np.mean([m.precision for m in new_metrics_list])),
                'avg_recall': float(np.mean([m.recall for m in new_metrics_list])),
                'avg_f1': float(np.mean([m.f1_score for m in new_metrics_list])),
                'avg_fpr': float(np.mean([m.false_positive_rate for m in new_metrics_list])),
                'avg_delay': float(np.mean([m.avg_detection_delay for m in new_metrics_list
                                           if m.avg_detection_delay > 0]))
            }
        
        # 打印汇总
        logger.info(f"\n{'='*60}")
        logger.info("对比评估汇总")
        logger.info(f"{'='*60}")
        
        orig = results['summary']['original_scheme']
        new = results['summary']['new_scheme']
        
        logger.info(f"\n原方案 (孤立森林 + DBSCAN):")
        logger.info(f"  平均精确率: {orig['avg_precision']:.4f}")
        logger.info(f"  平均召回率: {orig['avg_recall']:.4f}")
        logger.info(f"  平均F1分数: {orig['avg_f1']:.4f}")
        logger.info(f"  平均假阳性率: {orig['avg_fpr']:.4f}")
        logger.info(f"  平均检测延迟: {orig['avg_delay']:.6f} 秒")
        
        logger.info(f"\n新方案 (随机哈希森林 + HDBSCAN):")
        logger.info(f"  平均精确率: {new['avg_precision']:.4f}")
        logger.info(f"  平均召回率: {new['avg_recall']:.4f}")
        logger.info(f"  平均F1分数: {new['avg_f1']:.4f}")
        logger.info(f"  平均假阳性率: {new['avg_fpr']:.4f}")
        logger.info(f"  平均检测延迟: {new['avg_delay']:.6f} 秒")
        
        # 改进分析
        logger.info(f"\n改进分析:")
        logger.info(f"  F1分数改进: {(new['avg_f1'] - orig['avg_f1']) * 100:+.2f}%")
        logger.info(f"  假阳性率变化: {(new['avg_fpr'] - orig['avg_fpr']) * 100:+.2f}%")
        
        if orig['avg_delay'] > 0:
            delay_improvement = (orig['avg_delay'] - new['avg_delay']) / orig['avg_delay'] * 100
            logger.info(f"  检测延迟改进: {delay_improvement:+.2f}%")
        
        return results
    
    def generate_report(self, results: Dict) -> str:
        """
        生成对比评估报告
        
        参数:
            results: 评估结果
            
        返回:
            报告字符串
        """
        lines = []
        lines.append("="*70)
        lines.append("异常检测方案对比评估报告")
        lines.append("="*70)
        lines.append("")
        
        # 汇总
        orig = results['summary']['original_scheme']
        new = results['summary']['new_scheme']
        
        lines.append("【汇总指标】")
        lines.append("-"*70)
        lines.append(f"{'指标':<20} {'原方案(IF+DBSCAN)':<20} {'新方案(RHF+HDBSCAN)':<20} {'改进':<10}")
        lines.append("-"*70)
        
        metrics_list = [
            ('精确率(Precision)', 'avg_precision'),
            ('召回率(Recall)', 'avg_recall'),
            ('F1分数', 'avg_f1'),
            ('假阳性率(FPR)', 'avg_fpr'),
            ('检测延迟(秒)', 'avg_delay'),
        ]
        
        for metric_name, metric_key in metrics_list:
            orig_val = orig[metric_key]
            new_val = new[metric_key]
            
            if metric_key == 'avg_fpr':
                improvement = orig_val - new_val  # FPR降低是好的
            elif metric_key == 'avg_delay':
                if orig_val > 0:
                    improvement = (orig_val - new_val) / orig_val * 100
                else:
                    improvement = 0
            else:
                improvement = new_val - orig_val
            
            if metric_key == 'avg_delay':
                lines.append(f"{metric_name:<20} {orig_val:<20.6f} {new_val:<20.6f} {improvement:+.2f}%")
            else:
                lines.append(f"{metric_name:<20} {orig_val:<20.4f} {new_val:<20.4f} {improvement:+.4f}")
        
        lines.append("")
        lines.append("【各场景详情】")
        lines.append("-"*70)
        
        for scenario in results['scenarios']:
            lines.append(f"\n场景: {scenario['name']}")
            lines.append(f"描述: {scenario['description']}")
            lines.append(f"样本数: {scenario['n_samples']}, 异常比例: {scenario['anomaly_ratio']*100:.1f}%")
            
            orig = scenario['original_scheme']
            new = scenario['new_scheme']
            comp = scenario['comparison']
            
            lines.append(f"  原方案 - Precision: {orig['precision']:.4f}, Recall: {orig['recall']:.4f}, "
                        f"F1: {orig['f1_score']:.4f}")
            lines.append(f"  新方案 - Precision: {new['precision']:.4f}, Recall: {new['recall']:.4f}, "
                        f"F1: {new['f1_score']:.4f}")
            lines.append(f"  改进 - F1: {comp['f1_improvement']:+.4f}, "
                        f"FPR降低: {comp['fpr_reduction']:.4f}, "
                        f"延迟变化: {comp['delay_change']*100:+.2f}%")
        
        lines.append("")
        lines.append("="*70)
        lines.append("报告结束")
        lines.append("="*70)
        
        return "\n".join(lines)
