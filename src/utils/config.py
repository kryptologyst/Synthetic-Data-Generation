"""Configuration management for synthetic data generation."""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from omegaconf import DictConfig, OmegaConf


class Config:
    """Configuration class for synthetic data generation."""
    
    def __init__(self, config_path: Optional[str] = None) -> None:
        """Initialize configuration.
        
        Args:
            config_path: Path to configuration file. If None, uses default config.
        """
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "configs" / "default.yaml"
        
        self.config_path = Path(config_path)
        self._config: DictConfig = self._load_config()
    
    def _load_config(self) -> DictConfig:
        """Load configuration from YAML file."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        
        with open(self.config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        return OmegaConf.create(config_dict)
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by key.
        
        Args:
            key: Configuration key (supports dot notation).
            default: Default value if key not found.
            
        Returns:
            Configuration value.
        """
        return OmegaConf.select(self._config, key, default=default)
    
    def update(self, updates: Dict[str, Any]) -> None:
        """Update configuration with new values.
        
        Args:
            updates: Dictionary of configuration updates.
        """
        OmegaConf.set(self._config, updates)
    
    @property
    def data_dir(self) -> Path:
        """Get data directory path."""
        return Path(self.get("paths.data_dir", "data"))
    
    @property
    def output_dir(self) -> Path:
        """Get output directory path."""
        return Path(self.get("paths.output_dir", "outputs"))
    
    @property
    def assets_dir(self) -> Path:
        """Get assets directory path."""
        return Path(self.get("paths.assets_dir", "assets"))
    
    @property
    def random_seed(self) -> int:
        """Get random seed."""
        return self.get("experiment.random_seed", 42)
    
    @property
    def device(self) -> str:
        """Get computation device."""
        return self.get("experiment.device", "auto")


def load_config(config_path: Optional[str] = None) -> Config:
    """Load configuration from file.
    
    Args:
        config_path: Path to configuration file.
        
    Returns:
        Configuration object.
    """
    return Config(config_path)
