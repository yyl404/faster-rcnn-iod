"""
Configuration utilities
"""
import yaml
import os


def load_config(config_path):
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to config file
    
    Returns:
        config: Configuration dict
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config


def save_config(config, save_path):
    """
    Save configuration to YAML file
    
    Args:
        config: Configuration dict
        save_path: Path to save config
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    with open(save_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False)


def print_config(config, indent=0):
    """
    Pretty print configuration
    
    Args:
        config: Configuration dict
        indent: Indentation level
    """
    for key, value in config.items():
        if isinstance(value, dict):
            print('  ' * indent + f"{key}:")
            print_config(value, indent + 1)
        else:
            print('  ' * indent + f"{key}: {value}")
