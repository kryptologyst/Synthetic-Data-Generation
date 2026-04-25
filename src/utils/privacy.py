"""Privacy utilities and metrics for synthetic data generation."""

import hashlib
import re
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from diffprivlib import mechanisms
from sklearn.metrics import mutual_info_score


class PrivacyEngine:
    """Privacy engine for data anonymization and protection."""
    
    def __init__(self, hash_salt: Optional[str] = None) -> None:
        """Initialize privacy engine.
        
        Args:
            hash_salt: Salt for hashing sensitive data.
        """
        self.hash_salt = hash_salt or "synthetic_data_salt_2024"
    
    def hash_sensitive_data(self, data: Union[str, List[str]], algorithm: str = "sha256") -> Union[str, List[str]]:
        """Hash sensitive data to protect privacy.
        
        Args:
            data: Data to hash (string or list of strings).
            algorithm: Hashing algorithm to use.
            
        Returns:
            Hashed data.
        """
        if isinstance(data, str):
            return hashlib.new(algorithm, (data + self.hash_salt).encode()).hexdigest()[:16]
        else:
            return [self.hash_sensitive_data(item, algorithm) for item in data]
    
    def anonymize_ip(self, ip: str) -> str:
        """Anonymize IP address by masking last octet.
        
        Args:
            ip: IP address to anonymize.
            
        Returns:
            Anonymized IP address.
        """
        if not re.match(r'^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$', ip):
            return self.hash_sensitive_data(ip)
        
        parts = ip.split('.')
        parts[-1] = 'xxx'
        return '.'.join(parts)
    
    def anonymize_email(self, email: str) -> str:
        """Anonymize email address.
        
        Args:
            email: Email address to anonymize.
            
        Returns:
            Anonymized email address.
        """
        if '@' not in email:
            return self.hash_sensitive_data(email)
        
        local, domain = email.split('@', 1)
        return f"{local[:2]}***@{domain}"
    
    def add_differential_privacy_noise(
        self, 
        data: np.ndarray, 
        epsilon: float = 1.0,
        sensitivity: float = 1.0
    ) -> np.ndarray:
        """Add differential privacy noise to data.
        
        Args:
            data: Data to add noise to.
            epsilon: Privacy parameter (lower = more private).
            sensitivity: Sensitivity of the data.
            
        Returns:
            Data with added noise.
        """
        laplace_mech = mechanisms.Laplace(epsilon=epsilon, sensitivity=sensitivity)
        noise = np.array([laplace_mech.randomise(0) for _ in range(data.size)])
        return data + noise.reshape(data.shape)


class PrivacyMetrics:
    """Privacy metrics for evaluating synthetic data quality."""
    
    @staticmethod
    def mutual_information_score(real_data: pd.DataFrame, synthetic_data: pd.DataFrame) -> float:
        """Calculate mutual information between real and synthetic data.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            
        Returns:
            Mutual information score.
        """
        # Discretize continuous variables for MI calculation
        real_discrete = real_data.copy()
        synthetic_discrete = synthetic_data.copy()
        
        for col in real_data.select_dtypes(include=[np.number]).columns:
            real_discrete[col] = pd.cut(real_data[col], bins=10, labels=False)
            synthetic_discrete[col] = pd.cut(synthetic_data[col], bins=10, labels=False)
        
        # Calculate MI for each column
        mi_scores = []
        for col in real_data.columns:
            if col in synthetic_data.columns:
                mi = mutual_info_score(
                    real_discrete[col].fillna(0), 
                    synthetic_discrete[col].fillna(0)
                )
                mi_scores.append(mi)
        
        return np.mean(mi_scores) if mi_scores else 0.0
    
    @staticmethod
    def statistical_distance(real_data: pd.DataFrame, synthetic_data: pd.DataFrame) -> Dict[str, float]:
        """Calculate statistical distance metrics between real and synthetic data.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            
        Returns:
            Dictionary of distance metrics.
        """
        metrics = {}
        
        # Kolmogorov-Smirnov test for continuous variables
        from scipy.stats import ks_2samp
        
        for col in real_data.select_dtypes(include=[np.number]).columns:
            if col in synthetic_data.columns:
                ks_stat, _ = ks_2samp(real_data[col], synthetic_data[col])
                metrics[f"ks_{col}"] = ks_stat
        
        # Chi-square test for categorical variables
        from scipy.stats import chi2_contingency
        
        for col in real_data.select_dtypes(include=['object', 'category']).columns:
            if col in synthetic_data.columns:
                # Create contingency table
                real_counts = real_data[col].value_counts()
                synthetic_counts = synthetic_data[col].value_counts()
                
                # Align indices
                all_categories = set(real_counts.index) | set(synthetic_counts.index)
                real_aligned = real_counts.reindex(all_categories, fill_value=0)
                synthetic_aligned = synthetic_counts.reindex(all_categories, fill_value=0)
                
                # Chi-square test
                contingency = np.array([real_aligned.values, synthetic_aligned.values])
                if contingency.size > 0 and contingency.sum() > 0:
                    chi2, _, _, _ = chi2_contingency(contingency)
                    metrics[f"chi2_{col}"] = chi2
        
        return metrics
    
    @staticmethod
    def privacy_risk_score(synthetic_data: pd.DataFrame, k: int = 5) -> float:
        """Estimate privacy risk using k-anonymity concept.
        
        Args:
            synthetic_data: Synthetic dataset.
            k: Minimum group size for k-anonymity.
            
        Returns:
            Privacy risk score (lower is better).
        """
        # For simplicity, use a subset of columns for k-anonymity
        quasi_identifiers = synthetic_data.select_dtypes(include=[np.number]).columns[:3]
        
        if len(quasi_identifiers) == 0:
            return 0.0
        
        # Group by quasi-identifiers
        groups = synthetic_data.groupby(list(quasi_identifiers)).size()
        
        # Calculate percentage of groups with size < k
        small_groups = (groups < k).sum()
        total_groups = len(groups)
        
        if total_groups == 0:
            return 0.0
        
        return small_groups / total_groups
