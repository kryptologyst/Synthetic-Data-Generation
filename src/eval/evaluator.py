"""Comprehensive evaluator for synthetic data generation."""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from .metrics import PrivacyMetrics, StatisticalMetrics, UtilityMetrics

logger = logging.getLogger(__name__)


class SyntheticDataEvaluator:
    """Comprehensive evaluator for synthetic data quality and privacy."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """Initialize evaluator.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config or {}
        self.privacy_metrics = PrivacyMetrics()
        self.statistical_metrics = StatisticalMetrics()
        self.utility_metrics = UtilityMetrics()
    
    def evaluate(
        self, 
        real_data: pd.DataFrame, 
        synthetic_data: pd.DataFrame,
        target_col: Optional[str] = None,
        metrics: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Comprehensive evaluation of synthetic data.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            target_col: Target column for utility evaluation.
            metrics: List of metrics to compute.
            
        Returns:
            Dictionary of evaluation results.
        """
        if metrics is None:
            metrics = ["privacy", "statistical", "utility"]
        
        logger.info("Starting comprehensive evaluation...")
        results = {}
        
        # Privacy metrics
        if "privacy" in metrics:
            logger.info("Computing privacy metrics...")
            results["privacy"] = self._evaluate_privacy(real_data, synthetic_data)
        
        # Statistical metrics
        if "statistical" in metrics:
            logger.info("Computing statistical metrics...")
            results["statistical"] = self._evaluate_statistical(real_data, synthetic_data)
        
        # Utility metrics
        if "utility" in metrics and target_col:
            logger.info("Computing utility metrics...")
            results["utility"] = self._evaluate_utility(real_data, synthetic_data, target_col)
        
        # Overall score
        results["overall_score"] = self._calculate_overall_score(results)
        
        logger.info("Evaluation completed")
        return results
    
    def _evaluate_privacy(self, real_data: pd.DataFrame, synthetic_data: pd.DataFrame) -> Dict[str, float]:
        """Evaluate privacy metrics.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            
        Returns:
            Dictionary of privacy metrics.
        """
        privacy_results = {}
        
        # Mutual information
        privacy_results["mutual_information"] = self.privacy_metrics.mutual_information_score(
            real_data, synthetic_data
        )
        
        # Privacy risk score
        privacy_results["privacy_risk"] = self.privacy_metrics.privacy_risk_score(synthetic_data)
        
        return privacy_results
    
    def _evaluate_statistical(self, real_data: pd.DataFrame, synthetic_data: pd.DataFrame) -> Dict[str, Any]:
        """Evaluate statistical metrics.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            
        Returns:
            Dictionary of statistical metrics.
        """
        statistical_results = {}
        
        # Kolmogorov-Smirnov tests
        ks_results = self.statistical_metrics.kolmogorov_smirnov_test(real_data, synthetic_data)
        statistical_results["kolmogorov_smirnov"] = ks_results
        statistical_results["ks_mean"] = np.mean(list(ks_results.values())) if ks_results else 0.0
        
        # Chi-square tests
        chi2_results = self.statistical_metrics.chi_square_test(real_data, synthetic_data)
        statistical_results["chi_square"] = chi2_results
        statistical_results["chi2_mean"] = np.mean(list(chi2_results.values())) if chi2_results else 0.0
        
        # Correlation difference
        statistical_results["correlation_difference"] = self.statistical_metrics.correlation_difference(
            real_data, synthetic_data
        )
        
        return statistical_results
    
    def _evaluate_utility(
        self, 
        real_data: pd.DataFrame, 
        synthetic_data: pd.DataFrame, 
        target_col: str
    ) -> Dict[str, float]:
        """Evaluate utility metrics.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            target_col: Target column name.
            
        Returns:
            Dictionary of utility metrics.
        """
        utility_results = {}
        
        # Downstream task performance
        task_performance = self.utility_metrics.downstream_task_performance(
            real_data, synthetic_data, target_col
        )
        utility_results.update(task_performance)
        
        # Data quality score
        utility_results["data_quality"] = self.utility_metrics.data_quality_score(
            real_data, synthetic_data
        )
        
        return utility_results
    
    def _calculate_overall_score(self, results: Dict[str, Any]) -> float:
        """Calculate overall evaluation score.
        
        Args:
            results: Evaluation results.
            
        Returns:
            Overall score (0-1, higher is better).
        """
        scores = []
        
        # Privacy score (lower is better)
        if "privacy" in results:
            privacy_score = 1.0 - results["privacy"]["privacy_risk"]
            scores.append(privacy_score)
        
        # Statistical score (lower KS and Chi2 is better)
        if "statistical" in results:
            ks_score = 1.0 - min(1.0, results["statistical"]["ks_mean"])
            chi2_score = 1.0 - min(1.0, results["statistical"]["chi2_mean"] / 100)  # Normalize
            correlation_score = 1.0 - min(1.0, results["statistical"]["correlation_difference"])
            statistical_score = (ks_score + chi2_score + correlation_score) / 3
            scores.append(statistical_score)
        
        # Utility score
        if "utility" in results:
            utility_score = results["utility"]["data_quality"]
            scores.append(utility_score)
        
        return np.mean(scores) if scores else 0.0
    
    def compare_models(
        self, 
        real_data: pd.DataFrame, 
        synthetic_datasets: Dict[str, pd.DataFrame],
        target_col: Optional[str] = None
    ) -> pd.DataFrame:
        """Compare multiple synthetic datasets.
        
        Args:
            real_data: Real dataset.
            synthetic_datasets: Dictionary of model names to synthetic datasets.
            target_col: Target column for utility evaluation.
            
        Returns:
            DataFrame with comparison results.
        """
        logger.info(f"Comparing {len(synthetic_datasets)} models...")
        
        comparison_results = []
        
        for model_name, synthetic_data in tqdm(synthetic_datasets.items()):
            logger.info(f"Evaluating model: {model_name}")
            
            # Evaluate the model
            results = self.evaluate(real_data, synthetic_data, target_col)
            
            # Flatten results for DataFrame
            flat_results = {"model": model_name}
            self._flatten_results(results, flat_results)
            
            comparison_results.append(flat_results)
        
        # Create comparison DataFrame
        comparison_df = pd.DataFrame(comparison_results)
        
        # Sort by overall score
        if "overall_score" in comparison_df.columns:
            comparison_df = comparison_df.sort_values("overall_score", ascending=False)
        
        logger.info("Model comparison completed")
        return comparison_df
    
    def _flatten_results(self, results: Dict[str, Any], flat_dict: Dict[str, Any], prefix: str = "") -> None:
        """Flatten nested results dictionary.
        
        Args:
            results: Nested results dictionary.
            flat_dict: Dictionary to store flattened results.
            prefix: Prefix for keys.
        """
        for key, value in results.items():
            if isinstance(value, dict):
                self._flatten_results(value, flat_dict, f"{prefix}{key}_")
            else:
                flat_dict[f"{prefix}{key}"] = value
    
    def generate_report(self, results: Dict[str, Any]) -> str:
        """Generate a human-readable evaluation report.
        
        Args:
            results: Evaluation results.
            
        Returns:
            Formatted report string.
        """
        report = []
        report.append("=" * 50)
        report.append("SYNTHETIC DATA EVALUATION REPORT")
        report.append("=" * 50)
        
        # Overall score
        if "overall_score" in results:
            report.append(f"\nOverall Score: {results['overall_score']:.3f}")
        
        # Privacy metrics
        if "privacy" in results:
            report.append("\nPRIVACY METRICS:")
            report.append("-" * 20)
            for metric, value in results["privacy"].items():
                report.append(f"{metric}: {value:.3f}")
        
        # Statistical metrics
        if "statistical" in results:
            report.append("\nSTATISTICAL METRICS:")
            report.append("-" * 20)
            for metric, value in results["statistical"].items():
                if isinstance(value, dict):
                    report.append(f"{metric}:")
                    for sub_metric, sub_value in value.items():
                        report.append(f"  {sub_metric}: {sub_value:.3f}")
                else:
                    report.append(f"{metric}: {value:.3f}")
        
        # Utility metrics
        if "utility" in results:
            report.append("\nUTILITY METRICS:")
            report.append("-" * 20)
            for metric, value in results["utility"].items():
                report.append(f"{metric}: {value:.3f}")
        
        report.append("\n" + "=" * 50)
        
        return "\n".join(report)
