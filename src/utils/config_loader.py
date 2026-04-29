import yaml
import os
from typing import Dict, Any
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def load_config(config_path: str = None) -> Dict[str, Any]:
    """
    加载配置文件
    
    参数:
        config_path: 配置文件路径（可选）
        
    返回:
        配置字典
    """
    if config_path is None:
        # 默认配置路径
        config_path = Path(__file__).parent.parent.parent / 'config' / 'config.yaml'
    
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    logger.info(f"加载配置文件: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    logger.info("配置文件加载成功")
    return config


def update_config(config: Dict, key_path: str, value: Any) -> Dict:
    """
    更新配置字典中的值
    
    参数:
        config: 配置字典
        key_path: 键路径，使用点分隔（如 'isolation_forest.contamination'）
        value: 新值
        
    返回:
        更新后的配置字典
    """
    keys = key_path.split('.')
    current = config
    
    # 遍历到最后一个键的前一个
    for key in keys[:-1]:
        if key not in current:
            current[key] = {}
        current = current[key]
    
    # 设置值
    current[keys[-1]] = value
    
    return config


def get_config_value(config: Dict, key_path: str, default: Any = None) -> Any:
    """
    获取配置字典中的值
    
    参数:
        config: 配置字典
        key_path: 键路径，使用点分隔
        default: 默认值（可选）
        
    返回:
        配置值或默认值
    """
    keys = key_path.split('.')
    current = config
    
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return default
    
    return current
