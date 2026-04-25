"""Model explainability utilities for synthetic data generation."""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import mutual_info_regression

logger = logging.getLogger(__name__)


class ModelExplainer:
    """Model explainability utilities for synthetic data generation."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """Initialize model explainer.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config or {}
    
    def explain_feature_importance(
        self, 
        real_data: pd.DataFrame, 
        synthetic_data: pd.DataFrame,
        target_col: str,
        method: str = "permutation"
    ) -> Dict[str, Any]:
        """Explain feature importance differences between real and synthetic data.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            target_col: Target column name.
            method: Method for calculating importance.
            
        Returns:
            Feature importance explanation.
        """
        logger.info(f"Explaining feature importance using {method} method")
        
        # Prepare data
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
            logger.warning("No common features found")
            return {"error": "No common features found"}
        
        # Calculate feature importance
        if method == "permutation":
            importance_real = self._permutation_importance(X_real, y_real)
            importance_synthetic = self._permutation_importance(X_synthetic, y_synthetic)
        elif method == "mutual_info":
            importance_real = self._mutual_info_importance(X_real, y_real)
            importance_synthetic = self._mutual_info_importance(X_synthetic, y_synthetic)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Calculate differences
        importance_diff = {}
        for feature in common_cols:
            if feature in importance_real and feature in importance_synthetic:
                importance_diff[feature] = abs(importance_real[feature] - importance_synthetic[feature])
        
        # Sort by difference
        sorted_features = sorted(importance_diff.items(), key=lambda x: x[1], reverse=True)
        
        explanation = {
            "real_importance": importance_real,
            "synthetic_importance": importance_synthetic,
            "importance_difference": importance_diff,
            "top_differences": sorted_features[:10],
            "method": method
        }
        
        return explanation
    
    def _permutation_importance(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Calculate permutation importance.
        
        Args:
            X: Feature matrix.
            y: Target vector.
            
        Returns:
            Dictionary of feature importance scores.
        """
        # Train a simple model
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X, y)
        
        # Calculate permutation importance
        perm_importance = permutation_importance(model, X, y, n_repeats=10, random_state=42)
        
        # Create importance dictionary
        importance_dict = {}
        for i, feature in enumerate(X.columns):
            importance_dict[feature] = perm_importance.importances_mean[i]
        
        return importance_dict
    
    def _mutual_info_importance(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Calculate mutual information importance.
        
        Args:
            X: Feature matrix.
            y: Target vector.
            
        Returns:
            Dictionary of feature importance scores.
        """
        # Calculate mutual information
        mi_scores = mutual_info_regression(X, y, random_state=42)
        
        # Create importance dictionary
        importance_dict = {}
        for i, feature in enumerate(X.columns):
            importance_dict[feature] = mi_scores[i]
        
        return importance_dict
    
    def explain_data_drift(
        self, 
        real_data: pd.DataFrame, 
        synthetic_data: pd.DataFrame
    ) -> Dict[str, Any]:
        """Explain data drift between real and synthetic data.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            
        Returns:
            Data drift explanation.
        """
        logger.info("Explaining data drift")
        
        drift_explanation = {}
        
        # Statistical drift
        drift_explanation["statistical_drift"] = self._calculate_statistical_drift(real_data, synthetic_data)
        
        # Distribution drift
        drift_explanation["distribution_drift"] = self._calculate_distribution_drift(real_data, synthetic_data)
        
        # Correlation drift
        drift_explanation["correlation_drift"] = self._calculate_correlation_drift(real_data, synthetic_data)
        
        # Overall drift score
        drift_scores = []
        for drift_type, drift_data in drift_explanation.items():
            if isinstance(drift_data, dict) and "score" in drift_data:
                drift_scores.append(drift_data["score"])
        
        drift_explanation["overall_drift_score"] = np.mean(drift_scores) if drift_scores else 0.0
        
        return drift_explanation
    
    def _calculate_statistical_drift(self, real_data: pd.DataFrame, synthetic_data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate statistical drift.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            
        Returns:
            Statistical drift information.
        """
        drift_info = {}
        
        for col in real_data.select_dtypes(include=[np.number]).columns:
            if col in synthetic_data.columns:
                # Mean drift
                mean_real = real_data[col].mean()
                mean_synthetic = synthetic_data[col].mean()
                mean_drift = abs(mean_real - mean_synthetic) / (abs(mean_real) + 1e-8)
                
                # Std drift
                std_real = real_data[col].std()
                std_synthetic = synthetic_data[col].std()
                std_drift = abs(std_real - std_synthetic) / (abs(std_real) + 1e-8)
                
                drift_info[col] = {
                    "mean_drift": mean_drift,
                    "std_drift": std_drift,
                    "combined_drift": (mean_drift + std_drift) / 2
                }
        
        # Calculate overall score
        if drift_info:
            overall_score = np.mean([info["combined_drift"] for info in drift_info.values()])
        else:
            overall_score = 0.0
        
        return {
            "column_drift": drift_info,
            "score": overall_score
        }
    
    def _calculate_distribution_drift(self, real_data: pd.DataFrame, synthetic_data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate distribution drift.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            
        Returns:
            Distribution drift information.
        """
        from scipy.stats import ks_2samp
        
        drift_info = {}
        
        for col in real_data.select_dtypes(include=[np.number]).columns:
            if col in synthetic_data.columns:
                # Kolmogorov-Smirnov test
                ks_stat, p_value = ks_2samp(real_data[col], synthetic_data[col])
                
                drift_info[col] = {
                    "ks_statistic": ks_stat,
                    "p_value": p_value,
                    "drift_detected": p_value < 0.05
                }
        
        # Calculate overall score
        if drift_info:
            overall_score = np.mean([info["ks_statistic"] for info in drift_info.values()])
        else:
            overall_score = 0.0
        
        return {
            "column_drift": drift_info,
            "score": overall_score
        }
    
    def _calculate_correlation_drift(self, real_data: pd.DataFrame, synthetic_data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate correlation drift.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            
        Returns:
            Correlation drift information.
        """
        # Get numerical columns
        numerical_cols = real_data.select_dtypes(include=[np.number]).columns
        numerical_cols = [col for col in numerical_cols if col in synthetic_data.columns]
        
        if len(numerical_cols) < 2:
            return {"score": 0.0, "correlation_diff": {}}
        
        # Calculate correlation matrices
        real_corr = real_data[numerical_cols].corr()
        synthetic_corr = synthetic_data[numerical_cols].corr()
        
        # Calculate differences
        corr_diff = np.abs(real_corr - synthetic_corr)
        
        # Get upper triangle (excluding diagonal)
        upper_triangle = np.triu(corr_diff.values, k=1)
        upper_triangle = upper_triangle[upper_triangle > 0]
        
        # Calculate overall score
        overall_score = np.mean(upper_triangle) if len(upper_triangle) > 0 else 0.0
        
        return {
            "score": overall_score,
            "correlation_diff": corr_diff.to_dict()
        }
    
    def explain_privacy_risks(
        self, 
        synthetic_data: pd.DataFrame,
        k_values: List[int] = [3, 5, 10]
    ) -> Dict[str, Any]:
        """Explain privacy risks in synthetic data.
        
        Args:
            synthetic_data: Synthetic dataset.
            k_values: List of k values for k-anonymity.
            
        Returns:
            Privacy risk explanation.
        """
        logger.info("Explaining privacy risks")
        
        privacy_risks = {}
        
        # K-anonymity analysis
        privacy_risks["k_anonymity"] = self._analyze_k_anonymity(synthetic_data, k_values)
        
        # Re-identification risk
        privacy_risks["reidentification_risk"] = self._analyze_reidentification_risk(synthetic_data)
        
        # Attribute disclosure risk
        privacy_risks["attribute_disclosure"] = self._analyze_attribute_disclosure(synthetic_data)
        
        # Overall privacy risk score
        risk_scores = []
        for risk_type, risk_data in privacy_risks.items():
            if isinstance(risk_data, dict) and "score" in risk_data:
                risk_scores.append(risk_data["score"])
        
        privacy_risks["overall_privacy_risk"] = np.mean(risk_scores) if risk_scores else 0.0
        
        return privacy_risks
    
    def _analyze_k_anonymity(self, data: pd.DataFrame, k_values: List[int]) -> Dict[str, Any]:
        """Analyze k-anonymity.
        
        Args:
            data: Dataset to analyze.
            k_values: List of k values.
            
        Returns:
            K-anonymity analysis.
        """
        # Use first few numerical columns as quasi-identifiers
        quasi_identifiers = data.select_dtypes(include=[np.number]).columns[:3].tolist()
        
        if len(quasi_identifiers) == 0:
            return {"score": 0.0, "analysis": {}}
        
        k_anonymity_results = {}
        
        for k in k_values:
            # Group by quasi-identifiers
            groups = data.groupby(quasi_identifiers).size()
            
            # Count groups with size < k
            small_groups = (groups < k).sum()
            total_groups = len(groups)
            
            # Calculate percentage
            percentage = (small_groups / total_groups) * 100 if total_groups > 0 else 0
            
            k_anonymity_results[f"k_{k}"] = {
                "small_groups": small_groups,
                "total_groups": total_groups,
                "percentage": percentage,
                "compliant": percentage < 10  # Less than 10% non-compliant
            }
        
        # Calculate overall score
        scores = [result["percentage"] for result in k_anonymity_results.values()]
        overall_score = np.mean(scores) if scores else 0.0
        
        return {
            "score": overall_score,
            "analysis": k_anonymity_results
        }
    
    def _analyze_reidentification_risk(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze re-identification risk.
        
        Args:
            data: Dataset to analyze.
            
        Returns:
            Re-identification risk analysis.
        """
        # Simple heuristic: count unique combinations of key attributes
        key_attributes = data.select_dtypes(include=[np.number]).columns[:2].tolist()
        
        if len(key_attributes) == 0:
            return {"score": 0.0, "unique_combinations": 0}
        
        # Count unique combinations
        unique_combinations = data[key_attributes].drop_duplicates().shape[0]
        total_records = len(data)
        
        # Risk score based on uniqueness
        uniqueness_ratio = unique_combinations / total_records
        risk_score = min(1.0, uniqueness_ratio * 2)  # Scale to 0-1
        
        return {
            "score": risk_score,
            "unique_combinations": unique_combinations,
            "total_records": total_records,
            "uniqueness_ratio": uniqueness_ratio
        }
    
    def _analyze_attribute_disclosure(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze attribute disclosure risk.
        
        Args:
            data: Dataset to analyze.
            
        Returns:
            Attribute disclosure risk analysis.
        """
        disclosure_risks = {}
        
        for col in data.columns:
            if data[col].dtype in ['object', 'category']:
                # For categorical data, check for rare values
                value_counts = data[col].value_counts()
                rare_values = (value_counts < 5).sum()
                total_values = len(value_counts)
                
                if total_values > 0:
                    rare_ratio = rare_values / total_values
                    disclosure_risks[col] = {
                        "rare_values": rare_values,
                        "total_values": total_values,
                        "rare_ratio": rare_ratio,
                        "risk_level": "high" if rare_ratio > 0.3 else "medium" if rare_ratio > 0.1 else "low"
                    }
        
        # Calculate overall score
        if disclosure_risks:
            risk_scores = []
            for risk_info in disclosure_risks.values():
                if risk_info["risk_level"] == "high":
                    risk_scores.append(1.0)
                elif risk_info["risk_level"] == "medium":
                    risk_scores.append(0.5)
                else:
                    risk_scores.append(0.1)
            
            overall_score = np.mean(risk_scores)
        else:
            overall_score = 0.0
        
        return {
            "score": overall_score,
            "column_risks": disclosure_risks
        }
    
    def generate_explanation_report(
        self, 
        real_data: pd.DataFrame, 
        synthetic_data: pd.DataFrame,
        target_col: Optional[str] = None
    ) -> str:
        """Generate a comprehensive explanation report.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            target_col: Target column name.
            
        Returns:
            Formatted explanation report.
        """
        report = []
        report.append("=" * 60)
        report.append("SYNTHETIC DATA GENERATION EXPLANATION REPORT")
        report.append("=" * 60)
        
        # Data drift explanation
        drift_explanation = self.explain_data_drift(real_data, synthetic_data)
        report.append("\nDATA DRIFT ANALYSIS:")
        report.append("-" * 30)
        report.append(f"Overall Drift Score: {drift_explanation['overall_drift_score']:.3f}")
        
        # Statistical drift
        if "statistical_drift" in drift_explanation:
            stat_drift = drift_explanation["statistical_drift"]
            report.append(f"Statistical Drift: {stat_drift['score']:.3f}")
        
        # Distribution drift
        if "distribution_drift" in drift_explanation:
            dist_drift = drift_explanation["distribution_drift"]
            report.append(f"Distribution Drift: {dist_drift['score']:.3f}")
        
        # Correlation drift
        if "correlation_drift" in drift_explanation:
            corr_drift = drift_explanation["correlation_drift"]
            report.append(f"Correlation Drift: {corr_drift['score']:.3f}")
        
        # Privacy risks explanation
        privacy_risks = self.explain_privacy_risks(synthetic_data)
        report.append("\nPRIVACY RISK ANALYSIS:")
        report.append("-" * 30)
        report.append(f"Overall Privacy Risk: {privacy_risks['overall_privacy_risk']:.3f}")
        
        # K-anonymity
        if "k_anonymity" in privacy_risks:
            k_anon = privacy_risks["k_anonymity"]
            report.append(f"K-Anonymity Risk: {k_anon['score']:.3f}")
        
        # Re-identification risk
        if "reidentification_risk" in privacy_risks:
            reid_risk = privacy_risks["reidentification_risk"]
            report.append(f"Re-identification Risk: {reid_risk['score']:.3f}")
        
        # Feature importance (if target column provided)
        if target_col:
            feature_importance = self.explain_feature_importance(real_data, synthetic_data, target_col)
            report.append("\nFEATURE IMPORTANCE ANALYSIS:")
            report.append("-" * 30)
            
            if "top_differences" in feature_importance:
                report.append("Top Feature Importance Differences:")
                for feature, diff in feature_importance["top_differences"][:5]:
                    report.append(f"  {feature}: {diff:.3f}")
        
        # Recommendations
        report.append("\nRECOMMENDATIONS:")
        report.append("-" * 30)
        
        if drift_explanation["overall_drift_score"] > 0.3:
            report.append("- High data drift detected. Consider adjusting model parameters.")
        
        if privacy_risks["overall_privacy_risk"] > 0.5:
            report.append("- High privacy risk detected. Consider increasing privacy budget.")
        
        if drift_explanation["overall_drift_score"] < 0.1 and privacy_risks["overall_privacy_risk"] < 0.3:
            report.append("- Good balance between utility and privacy achieved.")
        
        report.append("\n" + "=" * 60)
        
        return "\n".join(report)
