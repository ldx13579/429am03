import pandas as pd
import numpy as np
from typing import List, Tuple, Optional
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class DataProcessor:
    """
    系统调用序列数据处理类
    用于加载、预处理和分割系统调用序列数据
    """
    
    def __init__(self, config: dict):
        """
        初始化数据处理器
        
        参数:
            config: 配置字典
        """
        self.config = config
        self.data_config = config.get('data', {})
        self.sequence_length = self.data_config.get('sequence_length', 100)
        self.window_size = self.data_config.get('window_size', 10)
        self.step_size = self.data_config.get('step_size', 5)
        
    def load_data(self, file_path: str) -> pd.DataFrame:
        """
        加载系统调用序列数据
        
        参数:
            file_path: 数据文件路径
            
        返回:
            加载的数据框
        """
        logger.info(f"加载数据文件: {file_path}")
        try:
            # 尝试读取CSV文件
            df = pd.read_csv(file_path)
            logger.info(f"成功加载数据，共 {len(df)} 条记录")
            return df
        except Exception as e:
            logger.error(f"加载数据失败: {e}")
            raise
            
    def preprocess_system_calls(self, df: pd.DataFrame, 
                                  syscall_column: str = 'syscall',
                                  timestamp_column: str = 'timestamp') -> pd.DataFrame:
        """
        预处理系统调用序列
        
        参数:
            df: 原始数据框
            syscall_column: 系统调用列名
            timestamp_column: 时间戳列名
            
        返回:
            预处理后的数据框
        """
        logger.info("开始预处理系统调用序列")
        
        # 检查必要的列是否存在
        required_columns = [syscall_column]
        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"必要的列 '{col}' 不存在于数据中")
        
        # 处理时间戳（如果存在）
        if timestamp_column in df.columns:
            # 确保时间戳是数值类型
            df[timestamp_column] = pd.to_numeric(df[timestamp_column], errors='coerce')
            # 计算时间间隔
            df['time_interval'] = df[timestamp_column].diff()
            df['time_interval'] = df['time_interval'].fillna(0)
        
        # 编码系统调用（将字符串转换为整数）
        if df[syscall_column].dtype == 'object':
            df['syscall_encoded'] = pd.factorize(df[syscall_column])[0]
        else:
            df['syscall_encoded'] = df[syscall_column]
        
        logger.info(f"预处理完成，共 {len(df)} 条记录")
        return df
    
    def extract_sequences(self, df: pd.DataFrame, 
                          syscall_column: str = 'syscall_encoded',
                          time_interval_column: str = 'time_interval') -> Tuple[np.ndarray, np.ndarray]:
        """
        从预处理后的数据中提取系统调用序列
        
        参数:
            df: 预处理后的数据框
            syscall_column: 系统调用列名
            time_interval_column: 时间间隔列名
            
        返回:
            系统调用序列数组和时间间隔序列数组
        """
        logger.info("开始提取系统调用序列")
        
        syscalls = df[syscall_column].values
        time_intervals = df.get(time_interval_column, np.zeros(len(df))).values
        
        # 使用滑动窗口提取序列
        sequences = []
        time_sequences = []
        
        n = len(syscalls)
        for i in range(0, n - self.sequence_length + 1, self.step_size):
            sequence = syscalls[i:i + self.sequence_length]
            time_seq = time_intervals[i:i + self.sequence_length]
            
            sequences.append(sequence)
            time_sequences.append(time_seq)
        
        sequences = np.array(sequences)
        time_sequences = np.array(time_sequences)
        
        logger.info(f"成功提取 {len(sequences)} 个序列，每个序列长度为 {self.sequence_length}")
        return sequences, time_sequences
    
    def sliding_window_features(self, sequences: np.ndarray, 
                                time_sequences: np.ndarray) -> List[dict]:
        """
        使用滑动窗口从序列中提取特征窗口
        
        参数:
            sequences: 系统调用序列数组
            time_sequences: 时间间隔序列数组
            
        返回:
            特征窗口列表，每个窗口包含系统调用和时间间隔
        """
        logger.info("开始使用滑动窗口提取特征窗口")
        
        all_windows = []
        
        for seq_idx, (sequence, time_seq) in enumerate(zip(sequences, time_sequences)):
            n = len(sequence)
            for i in range(0, n - self.window_size + 1, self.step_size):
                window_syscalls = sequence[i:i + self.window_size]
                window_times = time_seq[i:i + self.window_size]
                
                all_windows.append({
                    'sequence_idx': seq_idx,
                    'window_idx': i // self.step_size,
                    'syscalls': window_syscalls,
                    'time_intervals': window_times
                })
        
        logger.info(f"成功提取 {len(all_windows)} 个特征窗口")
        return all_windows
    
    def save_processed_data(self, sequences: np.ndarray, 
                           time_sequences: np.ndarray,
                           output_path: str):
        """
        保存处理后的数据
        
        参数:
            sequences: 系统调用序列数组
            time_sequences: 时间间隔序列数组
            output_path: 输出文件路径
        """
        logger.info(f"保存处理后的数据到: {output_path}")
        
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存为npz格式
        np.savez(output_path, 
                 sequences=sequences, 
                 time_sequences=time_sequences)
        
        logger.info("数据保存成功")
    
    def load_processed_data(self, input_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        加载处理后的数据
        
        参数:
            input_path: 输入文件路径
            
        返回:
            系统调用序列数组和时间间隔序列数组
        """
        logger.info(f"加载处理后的数据: {input_path}")
        
        data = np.load(input_path)
        sequences = data['sequences']
        time_sequences = data['time_sequences']
        
        logger.info(f"成功加载 {len(sequences)} 个序列")
        return sequences, time_sequences
