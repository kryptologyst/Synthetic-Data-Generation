"""Data generator for creating synthetic datasets."""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression

logger = logging.getLogger(__name__)


class DataGenerator:
    """Generator for creating synthetic datasets for testing and demonstration."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """Initialize data generator.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config or {}
        
        # Default parameters
        self.default_config = {
            "n_samples": 1000,
            "n_features": 10,
            "n_informative": 5,
            "n_redundant": 2,
            "n_classes": 2,
            "noise": 0.1,
            "class_sep": 1.0,
            "random_state": 42,
        }
        
        self.config = {**self.default_config, **self.config}
    
    def generate_classification_data(
        self, 
        n_samples: Optional[int] = None,
        feature_names: Optional[List[str]] = None,
        target_name: str = "target"
    ) -> pd.DataFrame:
        """Generate synthetic classification dataset.
        
        Args:
            n_samples: Number of samples to generate.
            feature_names: Names for features.
            target_name: Name for target variable.
            
        Returns:
            Generated classification dataset.
        """
        n_samples = n_samples or self.config["n_samples"]
        
        # Generate data
        X, y = make_classification(
            n_samples=n_samples,
            n_features=self.config["n_features"],
            n_informative=self.config["n_informative"],
            n_redundant=self.config["n_redundant"],
            n_classes=self.config["n_classes"],
            noise=self.config["noise"],
            class_sep=self.config["class_sep"],
            random_state=self.config["random_state"]
        )
        
        # Create feature names
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(self.config["n_features"])]
        
        # Create DataFrame
        df = pd.DataFrame(X, columns=feature_names)
        df[target_name] = y
        
        logger.info(f"Generated classification dataset with {len(df)} samples and {len(feature_names)} features")
        
        return df
    
    def generate_regression_data(
        self, 
        n_samples: Optional[int] = None,
        feature_names: Optional[List[str]] = None,
        target_name: str = "target"
    ) -> pd.DataFrame:
        """Generate synthetic regression dataset.
        
        Args:
            n_samples: Number of samples to generate.
            feature_names: Names for features.
            target_name: Name for target variable.
            
        Returns:
            Generated regression dataset.
        """
        n_samples = n_samples or self.config["n_samples"]
        
        # Generate data
        X, y = make_regression(
            n_samples=n_samples,
            n_features=self.config["n_features"],
            n_informative=self.config["n_informative"],
            noise=self.config["noise"],
            random_state=self.config["random_state"]
        )
        
        # Create feature names
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(self.config["n_features"])]
        
        # Create DataFrame
        df = pd.DataFrame(X, columns=feature_names)
        df[target_name] = y
        
        logger.info(f"Generated regression dataset with {len(df)} samples and {len(feature_names)} features")
        
        return df
    
    def generate_financial_data(
        self, 
        n_samples: Optional[int] = None,
        include_personal_info: bool = False
    ) -> pd.DataFrame:
        """Generate synthetic financial dataset.
        
        Args:
            n_samples: Number of samples to generate.
            include_personal_info: Whether to include personal information fields.
            
        Returns:
            Generated financial dataset.
        """
        n_samples = n_samples or self.config["n_samples"]
        
        # Generate base financial features
        np.random.seed(self.config["random_state"])
        
        data = {}
        
        # Financial features
        data["income"] = np.random.lognormal(10, 0.5, n_samples)
        data["age"] = np.random.normal(45, 15, n_samples).astype(int)
        data["debt_ratio"] = np.random.beta(2, 5, n_samples)
        data["credit_score"] = np.random.normal(650, 100, n_samples).astype(int)
        data["loan_amount"] = np.random.lognormal(8, 1, n_samples)
        data["employment_years"] = np.random.exponential(5, n_samples).astype(int)
        
        # Ensure realistic ranges
        data["age"] = np.clip(data["age"], 18, 80)
        data["credit_score"] = np.clip(data["credit_score"], 300, 850)
        data["debt_ratio"] = np.clip(data["debt_ratio"], 0, 1)
        
        # Generate target (loan default) based on features
        default_prob = (
            0.1 +  # Base probability
            0.3 * (data["debt_ratio"] > 0.4) +  # High debt ratio
            0.2 * (data["credit_score"] < 600) +  # Low credit score
            0.1 * (data["age"] < 25) +  # Young age
            0.1 * (data["employment_years"] < 2)  # Short employment
        )
        data["default"] = np.random.binomial(1, default_prob, n_samples)
        
        # Add personal information if requested (anonymized)
        if include_personal_info:
            data["email_hash"] = [f"user_{i:06d}@example.com" for i in range(n_samples)]
            data["ip_hash"] = [f"192.168.1.{i % 255}" for i in range(n_samples)]
        
        df = pd.DataFrame(data)
        
        logger.info(f"Generated financial dataset with {len(df)} samples")
        
        return df
    
    def generate_network_data(
        self, 
        n_samples: Optional[int] = None,
        include_sensitive: bool = False
    ) -> pd.DataFrame:
        """Generate synthetic network traffic dataset.
        
        Args:
            n_samples: Number of samples to generate.
            include_sensitive: Whether to include sensitive network information.
            
        Returns:
            Generated network dataset.
        """
        n_samples = n_samples or self.config["n_samples"]
        
        np.random.seed(self.config["random_state"])
        
        data = {}
        
        # Network features
        data["packet_count"] = np.random.poisson(100, n_samples)
        data["byte_count"] = data["packet_count"] * np.random.exponential(1000, n_samples)
        data["duration"] = np.random.exponential(10, n_samples)
        data["protocol"] = np.random.choice(["TCP", "UDP", "ICMP"], n_samples)
        data["port"] = np.random.choice([80, 443, 22, 21, 25, 53, 110, 143], n_samples)
        
        # Calculate derived features
        data["packets_per_second"] = data["packet_count"] / (data["duration"] + 1)
        data["bytes_per_packet"] = data["byte_count"] / (data["packet_count"] + 1)
        
        # Generate target (anomaly detection)
        anomaly_prob = (
            0.05 +  # Base probability
            0.3 * (data["packets_per_second"] > 1000) +  # High packet rate
            0.2 * (data["bytes_per_packet"] > 5000) +  # Large packets
            0.1 * (data["port"].isin([22, 21]))  # SSH/FTP
        )
        data["anomaly"] = np.random.binomial(1, anomaly_prob, n_samples)
        
        # Add sensitive information if requested (anonymized)
        if include_sensitive:
            data["src_ip_hash"] = [f"192.168.{i % 255}.{j % 255}" for i, j in zip(range(n_samples), range(n_samples, 2*n_samples))]
            data["dst_ip_hash"] = [f"10.0.{i % 255}.{j % 255}" for i, j in zip(range(n_samples), range(n_samples, 2*n_samples))]
        
        df = pd.DataFrame(data)
        
        logger.info(f"Generated network dataset with {len(df)} samples")
        
        return df
    
    def generate_healthcare_data(
        self, 
        n_samples: Optional[int] = None,
        include_pii: bool = False
    ) -> pd.DataFrame:
        """Generate synthetic healthcare dataset.
        
        Args:
            n_samples: Number of samples to generate.
            include_pii: Whether to include personally identifiable information.
            
        Returns:
            Generated healthcare dataset.
        """
        n_samples = n_samples or self.config["n_samples"]
        
        np.random.seed(self.config["random_state"])
        
        data = {}
        
        # Healthcare features
        data["age"] = np.random.normal(50, 20, n_samples).astype(int)
        data["gender"] = np.random.choice(["M", "F"], n_samples)
        data["bmi"] = np.random.normal(25, 5, n_samples)
        data["blood_pressure_systolic"] = np.random.normal(120, 20, n_samples)
        data["blood_pressure_diastolic"] = np.random.normal(80, 15, n_samples)
        data["cholesterol"] = np.random.normal(200, 50, n_samples)
        data["glucose"] = np.random.normal(100, 30, n_samples)
        
        # Ensure realistic ranges
        data["age"] = np.clip(data["age"], 18, 100)
        data["bmi"] = np.clip(data["bmi"], 15, 50)
        data["blood_pressure_systolic"] = np.clip(data["blood_pressure_systolic"], 80, 200)
        data["blood_pressure_diastolic"] = np.clip(data["blood_pressure_diastolic"], 50, 120)
        
        # Generate target (disease risk)
        risk_score = (
            0.1 * (data["age"] > 65) +
            0.2 * (data["bmi"] > 30) +
            0.3 * (data["blood_pressure_systolic"] > 140) +
            0.2 * (data["cholesterol"] > 240) +
            0.2 * (data["glucose"] > 126)
        )
        data["disease_risk"] = np.random.binomial(1, risk_score, n_samples)
        
        # Add PII if requested (anonymized)
        if include_pii:
            data["patient_id_hash"] = [f"PAT_{i:06d}" for i in range(n_samples)]
            data["ssn_hash"] = [f"***-**-{i:04d}" for i in range(n_samples)]
        
        df = pd.DataFrame(data)
        
        logger.info(f"Generated healthcare dataset with {len(df)} samples")
        
        return df
