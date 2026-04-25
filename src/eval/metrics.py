"""Evaluation metrics for synthetic data generation."""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.metrics import mutual_info_score
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier

logger = logging.getLogger(__name__)


class PrivacyMetrics:
    """Privacy metrics for evaluating synthetic data."""
    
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
            if col in synthetic_data.columns:
                # Use quantile-based binning
                bins = np.quantile(real_data[col].dropna(), np.linspace(0, 1, 11))
                bins = np.unique(bins)  # Remove duplicates
                
                if len(bins) > 1:
                    real_discrete[col] = pd.cut(real_data[col], bins=bins, labels=False, include_lowest=True)
                    synthetic_discrete[col] = pd.cut(synthetic_data[col], bins=bins, labels=False, include_lowest=True)
        
        # Calculate MI for each column
        mi_scores = []
        for col in real_data.columns:
            if col in synthetic_data.columns:
                try:
                    mi = mutual_info_score(
                        real_discrete[col].fillna(0), 
                        synthetic_discrete[col].fillna(0)
                    )
                    mi_scores.append(mi)
                except Exception as e:
                    logger.warning(f"Could not calculate MI for column {col}: {e}")
        
        return np.mean(mi_scores) if mi_scores else 0.0
    
    @staticmethod
    def privacy_risk_score(synthetic_data: pd.DataFrame, k: int = 5) -> float:
        """Estimate privacy risk using k-anonymity concept.
        
        Args:
            synthetic_data: Synthetic dataset.
            k: Minimum group size for k-anonymity.
            
        Returns:
            Privacy risk score (lower is better).
        """
        # Use a subset of columns for k-anonymity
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


class StatisticalMetrics:
    """Statistical metrics for evaluating synthetic data quality."""
    
    @staticmethod
    def kolmogorov_smirnov_test(real_data: pd.DataFrame, synthetic_data: pd.DataFrame) -> Dict[str, float]:
        """Calculate Kolmogorov-Smirnov test statistics.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            
        Returns:
            Dictionary of KS test statistics for each numerical column.
        """
        ks_stats = {}
        
        for col in real_data.select_dtypes(include=[np.number]).columns:
            if col in synthetic_data.columns:
                try:
                    ks_stat, _ = ks_2samp(real_data[col].dropna(), synthetic_data[col].dropna())
                    ks_stats[f"ks_{col}"] = ks_stat
                except Exception as e:
                    logger.warning(f"Could not calculate KS test for column {col}: {e}")
        
        return ks_stats
    
    @staticmethod
    def chi_square_test(real_data: pd.DataFrame, synthetic_data: pd.DataFrame) -> Dict[str, float]:
        """Calculate Chi-square test statistics for categorical variables.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            
        Returns:
            Dictionary of Chi-square test statistics for each categorical column.
        """
        chi2_stats = {}
        
        for col in real_data.select_dtypes(include=['object', 'category']).columns:
            if col in synthetic_data.columns:
                try:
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
                        chi2_stats[f"chi2_{col}"] = chi2
                except Exception as e:
                    logger.warning(f"Could not calculate Chi-square test for column {col}: {e}")
        
        return chi2_stats
    
    @staticmethod
    def correlation_difference(real_data: pd.DataFrame, synthetic_data: pd.DataFrame) -> float:
        """Calculate correlation matrix difference.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            
        Returns:
            Mean absolute difference in correlation matrices.
        """
        # Get numerical columns
        numerical_cols = real_data.select_dtypes(include=[np.number]).columns
        numerical_cols = [col for col in numerical_cols if col in synthetic_data.columns]
        
        if len(numerical_cols) < 2:
            return 0.0
        
        # Calculate correlation matrices
        real_corr = real_data[numerical_cols].corr()
        synthetic_corr = synthetic_data[numerical_cols].corr()
        
        # Calculate mean absolute difference
        diff = np.abs(real_corr - synthetic_corr)
        return diff.values[np.triu_indices_from(diff.values, k=1)].mean()


class UtilityMetrics:
    """Utility metrics for evaluating synthetic data usefulness."""
    
    @staticmethod
    def downstream_task_performance(
        real_data: pd.DataFrame, 
        synthetic_data: pd.DataFrame, 
        target_col: str,
        cv_folds: int = 5
    ) -> Dict[str, float]:
        """Evaluate synthetic data utility using downstream task performance.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            target_col: Target column name.
            cv_folds: Number of cross-validation folds.
            
        Returns:
            Dictionary of performance metrics.
        """
        if target_col not in real_data.columns or target_col not in synthetic_data.columns:
            logger.warning(f"Target column {target_col} not found in data")
            return {"accuracy": 0.0, "f1_score": 0.0}
        
        # Prepare features and target
        X_real = real_data.drop(columns=[target_col])
        y_real = real_data[target_col]
        X_synthetic = synthetic_data.drop(columns=[target_col])
        y_synthetic = synthetic_data[target_col]
        
        # Handle categorical variables
        X_real = pd.get_dummies(X_real)
        X_synthetic = pd.get_dummies(X_synthetic)
        
        # Align columns
        common_cols = set(X_real.columns) & set(X_synthetic.columns)
        X_real = X_real[list(common_cols)]
        X_synthetic = X_synthetic[list(common_cols)]
        
        if len(common_cols) == 0:
            logger.warning("No common features found between real and synthetic data")
            return {"accuracy": 0.0, "f1_score": 0.0}
        
        # Train on synthetic, test on real
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        
        try:
            # Cross-validation on synthetic data
            cv_scores = cross_val_score(model, X_synthetic, y_synthetic, cv=cv_folds, scoring='accuracy')
            synthetic_accuracy = cv_scores.mean()
            
            # Train on synthetic, test on real
            model.fit(X_synthetic, y_synthetic)
            real_accuracy = model.score(X_real, y_real)
            
            return {
                "synthetic_accuracy": synthetic_accuracy,
                "real_accuracy": real_accuracy,
                "accuracy_gap": abs(synthetic_accuracy - real_accuracy)
            }
        except Exception as e:
            logger.warning(f"Could not evaluate downstream task performance: {e}")
            return {"accuracy": 0.0, "f1_score": 0.0}
    
    @staticmethod
    def data_quality_score(real_data: pd.DataFrame, synthetic_data: pd.DataFrame) -> float:
        """Calculate overall data quality score.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            
        Returns:
            Data quality score (0-1, higher is better).
        """
        scores = []
        
        # Check for missing values
        real_missing = real_data.isnull().sum().sum() / (len(real_data) * len(real_data.columns))
        synthetic_missing = synthetic_data.isnull().sum().sum() / (len(synthetic_data) * len(synthetic_data.columns))
        missing_score = 1.0 - abs(real_missing - synthetic_missing)
        scores.append(missing_score)
        
        # Check for outliers (using IQR method)
        for col in real_data.select_dtypes(include=[np.number]).columns:
            if col in synthetic_data.columns:
                try:
                    Q1_real = real_data[col].quantile(0.25)
                    Q3_real = real_data[col].quantile(0.75)
                    IQR_real = Q3_real - Q1_real
                    outliers_real = ((real_data[col] < (Q1_real - 1.5 * IQR_real)) | 
                                   (real_data[col] > (Q3_real + 1.5 * IQR_real))).sum()
                    
                    Q1_synthetic = synthetic_data[col].quantile(0.25)
                    Q3_synthetic = synthetic_data[col].quantile(0.75)
                    IQR_synthetic = Q3_synthetic - Q1_synthetic
                    outliers_synthetic = ((synthetic_data[col] < (Q1_synthetic - 1.5 * IQR_synthetic)) | 
                                        (synthetic_data[col] > (Q3_synthetic + 1.5 * IQR_synthetic))).sum()
                    
                    outlier_ratio_real = outliers_real / len(real_data)
                    outlier_ratio_synthetic = outliers_synthetic / len(synthetic_data)
                    outlier_score = 1.0 - abs(outlier_ratio_real - outlier_ratio_synthetic)
                    scores.append(outlier_score)
                except Exception as e:
                    logger.warning(f"Could not calculate outlier score for column {col}: {e}")
        
        return np.mean(scores) if scores else 0.0
