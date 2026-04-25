"""Data processor for handling data preprocessing and privacy protection."""

import logging
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from ..utils.privacy import PrivacyEngine

logger = logging.getLogger(__name__)


class DataProcessor:
    """Data processor for preprocessing and privacy protection."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """Initialize data processor.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config or {}
        self.privacy_engine = PrivacyEngine(
            hash_salt=self.config.get("hash_salt", "synthetic_data_salt_2024")
        )
        
        # Sensitive column patterns
        self.sensitive_patterns = {
            "email": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
            "phone": r"(\+?1[-.\s]?)?\(?([0-9]{3})\)?[-.\s]?([0-9]{3})[-.\s]?([0-9]{4})",
            "ssn": r"\b\d{3}-?\d{2}-?\d{4}\b",
            "ip": r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b",
            "credit_card": r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b",
        }
    
    def preprocess_data(
        self, 
        data: pd.DataFrame, 
        target_col: Optional[str] = None,
        handle_missing: str = "fill",
        normalize: bool = True
    ) -> pd.DataFrame:
        """Preprocess data for synthetic generation.
        
        Args:
            data: Input data.
            target_col: Target column name.
            handle_missing: Strategy for handling missing values.
            normalize: Whether to normalize numerical features.
            
        Returns:
            Preprocessed data.
        """
        logger.info("Preprocessing data...")
        
        processed_data = data.copy()
        
        # Handle missing values
        processed_data = self._handle_missing_values(processed_data, handle_missing)
        
        # Encode categorical variables
        processed_data = self._encode_categorical(processed_data, target_col)
        
        # Normalize numerical features
        if normalize:
            processed_data = self._normalize_numerical(processed_data, target_col)
        
        logger.info(f"Preprocessing completed. Shape: {processed_data.shape}")
        
        return processed_data
    
    def _handle_missing_values(self, data: pd.DataFrame, strategy: str) -> pd.DataFrame:
        """Handle missing values in the dataset.
        
        Args:
            data: Input data.
            strategy: Strategy for handling missing values.
            
        Returns:
            Data with missing values handled.
        """
        if strategy == "drop":
            data = data.dropna()
        elif strategy == "fill":
            for col in data.columns:
                if data[col].dtype in ['object', 'category']:
                    data[col] = data[col].fillna('unknown')
                else:
                    data[col] = data[col].fillna(data[col].median())
        elif strategy == "interpolate":
            data = data.interpolate()
        
        return data
    
    def _encode_categorical(self, data: pd.DataFrame, target_col: Optional[str] = None) -> pd.DataFrame:
        """Encode categorical variables.
        
        Args:
            data: Input data.
            target_col: Target column name.
            
        Returns:
            Data with encoded categorical variables.
        """
        encoded_data = data.copy()
        
        for col in data.columns:
            if col == target_col:
                continue
                
            if data[col].dtype == 'object':
                # Use label encoding for simplicity
                encoded_data[col] = pd.Categorical(data[col]).codes
        
        return encoded_data
    
    def _normalize_numerical(self, data: pd.DataFrame, target_col: Optional[str] = None) -> pd.DataFrame:
        """Normalize numerical features.
        
        Args:
            data: Input data.
            target_col: Target column name.
            
        Returns:
            Data with normalized numerical features.
        """
        normalized_data = data.copy()
        
        for col in data.select_dtypes(include=[np.number]).columns:
            if col == target_col:
                continue
                
            # Min-max normalization
            col_min = data[col].min()
            col_max = data[col].max()
            
            if col_max > col_min:
                normalized_data[col] = (data[col] - col_min) / (col_max - col_min)
        
        return normalized_data
    
    def anonymize_data(
        self, 
        data: pd.DataFrame, 
        sensitive_columns: Optional[List[str]] = None,
        anonymization_level: str = "medium"
    ) -> pd.DataFrame:
        """Anonymize sensitive data.
        
        Args:
            data: Input data.
            sensitive_columns: List of sensitive column names.
            anonymization_level: Level of anonymization (low, medium, high).
            
        Returns:
            Anonymized data.
        """
        logger.info(f"Anonymizing data with level: {anonymization_level}")
        
        anonymized_data = data.copy()
        
        # Auto-detect sensitive columns if not provided
        if sensitive_columns is None:
            sensitive_columns = self._detect_sensitive_columns(data)
        
        # Apply anonymization based on level
        if anonymization_level == "low":
            anonymized_data = self._low_anonymization(anonymized_data, sensitive_columns)
        elif anonymization_level == "medium":
            anonymized_data = self._medium_anonymization(anonymized_data, sensitive_columns)
        elif anonymization_level == "high":
            anonymized_data = self._high_anonymization(anonymized_data, sensitive_columns)
        
        logger.info(f"Anonymization completed. Processed {len(sensitive_columns)} sensitive columns")
        
        return anonymized_data
    
    def _detect_sensitive_columns(self, data: pd.DataFrame) -> List[str]:
        """Detect potentially sensitive columns.
        
        Args:
            data: Input data.
            
        Returns:
            List of sensitive column names.
        """
        sensitive_columns = []
        
        for col in data.columns:
            col_lower = col.lower()
            
            # Check column name patterns
            if any(pattern in col_lower for pattern in ['email', 'phone', 'ssn', 'ip', 'credit', 'card']):
                sensitive_columns.append(col)
                continue
            
            # Check data patterns
            if data[col].dtype == 'object':
                sample_values = data[col].dropna().head(10).astype(str)
                
                for pattern_name, pattern in self.sensitive_patterns.items():
                    if any(sample_values.str.contains(pattern, regex=True, na=False)):
                        sensitive_columns.append(col)
                        break
        
        return sensitive_columns
    
    def _low_anonymization(self, data: pd.DataFrame, sensitive_columns: List[str]) -> pd.DataFrame:
        """Apply low-level anonymization.
        
        Args:
            data: Input data.
            sensitive_columns: List of sensitive column names.
            
        Returns:
            Data with low-level anonymization.
        """
        anonymized_data = data.copy()
        
        for col in sensitive_columns:
            if col in data.columns:
                if 'email' in col.lower():
                    anonymized_data[col] = data[col].apply(self.privacy_engine.anonymize_email)
                elif 'ip' in col.lower():
                    anonymized_data[col] = data[col].apply(self.privacy_engine.anonymize_ip)
                else:
                    anonymized_data[col] = data[col].apply(self.privacy_engine.hash_sensitive_data)
        
        return anonymized_data
    
    def _medium_anonymization(self, data: pd.DataFrame, sensitive_columns: List[str]) -> pd.DataFrame:
        """Apply medium-level anonymization.
        
        Args:
            data: Input data.
            sensitive_columns: List of sensitive column names.
            
        Returns:
            Data with medium-level anonymization.
        """
        anonymized_data = data.copy()
        
        for col in sensitive_columns:
            if col in data.columns:
                # Hash all sensitive data
                anonymized_data[col] = data[col].apply(self.privacy_engine.hash_sensitive_data)
        
        return anonymized_data
    
    def _high_anonymization(self, data: pd.DataFrame, sensitive_columns: List[str]) -> pd.DataFrame:
        """Apply high-level anonymization.
        
        Args:
            data: Input data.
            sensitive_columns: List of sensitive column names.
            
        Returns:
            Data with high-level anonymization.
        """
        anonymized_data = data.copy()
        
        for col in sensitive_columns:
            if col in data.columns:
                # Remove sensitive columns entirely
                anonymized_data = anonymized_data.drop(columns=[col])
        
        return anonymized_data
    
    def validate_data_quality(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Validate data quality.
        
        Args:
            data: Input data.
            
        Returns:
            Dictionary of quality metrics.
        """
        quality_metrics = {}
        
        # Basic statistics
        quality_metrics["n_samples"] = len(data)
        quality_metrics["n_features"] = len(data.columns)
        quality_metrics["missing_values"] = data.isnull().sum().sum()
        quality_metrics["missing_percentage"] = (data.isnull().sum().sum() / (len(data) * len(data.columns))) * 100
        
        # Duplicate rows
        quality_metrics["duplicate_rows"] = data.duplicated().sum()
        quality_metrics["duplicate_percentage"] = (data.duplicated().sum() / len(data)) * 100
        
        # Data types
        quality_metrics["numerical_columns"] = len(data.select_dtypes(include=[np.number]).columns)
        quality_metrics["categorical_columns"] = len(data.select_dtypes(include=['object', 'category']).columns)
        
        # Outliers (for numerical columns)
        outlier_counts = []
        for col in data.select_dtypes(include=[np.number]).columns:
            Q1 = data[col].quantile(0.25)
            Q3 = data[col].quantile(0.75)
            IQR = Q3 - Q1
            outliers = ((data[col] < (Q1 - 1.5 * IQR)) | (data[col] > (Q3 + 1.5 * IQR))).sum()
            outlier_counts.append(outliers)
        
        quality_metrics["outliers"] = sum(outlier_counts)
        quality_metrics["outlier_percentage"] = (sum(outlier_counts) / (len(data) * len(data.select_dtypes(include=[np.number]).columns))) * 100
        
        return quality_metrics
