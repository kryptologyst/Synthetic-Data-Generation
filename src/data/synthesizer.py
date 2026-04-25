"""Main data synthesizer for generating synthetic data."""

import logging
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from tqdm import tqdm

from ..models import (
    BaseSyntheticDataGenerator,
    CTGANGenerator,
    TVAEGenerator,
    GaussianCopulaGenerator,
    PrivacyPreservingGenerator,
)
from ..eval import SyntheticDataEvaluator
from .generator import DataGenerator
from .processor import DataProcessor

logger = logging.getLogger(__name__)


class DataSynthesizer:
    """Main class for synthetic data generation with privacy protection."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """Initialize data synthesizer.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config or {}
        self.data_generator = DataGenerator(config)
        self.data_processor = DataProcessor(config)
        self.evaluator = SyntheticDataEvaluator(config)
        
        # Available models
        self.models = {
            "ctgan": CTGANGenerator,
            "tvae": TVAEGenerator,
            "gaussian_copula": GaussianCopulaGenerator,
            "privacy_preserving": PrivacyPreservingGenerator,
        }
        
        self.trained_models: Dict[str, BaseSyntheticDataGenerator] = {}
    
    def generate_sample_data(
        self, 
        data_type: str = "classification",
        n_samples: int = 1000,
        include_sensitive: bool = False
    ) -> pd.DataFrame:
        """Generate sample data for demonstration.
        
        Args:
            data_type: Type of data to generate.
            n_samples: Number of samples to generate.
            include_sensitive: Whether to include sensitive information.
            
        Returns:
            Generated sample data.
        """
        logger.info(f"Generating {data_type} sample data with {n_samples} samples")
        
        if data_type == "classification":
            return self.data_generator.generate_classification_data(n_samples)
        elif data_type == "regression":
            return self.data_generator.generate_regression_data(n_samples)
        elif data_type == "financial":
            return self.data_generator.generate_financial_data(n_samples, include_sensitive)
        elif data_type == "network":
            return self.data_generator.generate_network_data(n_samples, include_sensitive)
        elif data_type == "healthcare":
            return self.data_generator.generate_healthcare_data(n_samples, include_sensitive)
        else:
            raise ValueError(f"Unknown data type: {data_type}")
    
    def train_model(
        self, 
        data: pd.DataFrame, 
        model_type: str = "ctgan",
        target_col: Optional[str] = None,
        anonymize: bool = True
    ) -> BaseSyntheticDataGenerator:
        """Train a synthetic data generation model.
        
        Args:
            data: Training data.
            model_type: Type of model to train.
            target_col: Target column name.
            anonymize: Whether to anonymize sensitive data.
            
        Returns:
            Trained model.
        """
        logger.info(f"Training {model_type} model...")
        
        # Anonymize data if requested
        if anonymize:
            data = self.data_processor.anonymize_data(data)
        
        # Preprocess data
        processed_data = self.data_processor.preprocess_data(data, target_col)
        
        # Initialize and train model
        if model_type not in self.models:
            raise ValueError(f"Unknown model type: {model_type}")
        
        model_class = self.models[model_type]
        model = model_class(self.config.get("models", {}).get(model_type, {}))
        
        # Train the model
        model.fit(processed_data)
        
        # Store trained model
        self.trained_models[model_type] = model
        
        logger.info(f"{model_type} model trained successfully")
        
        return model
    
    def generate_synthetic_data(
        self, 
        model_type: str = "ctgan",
        n_samples: int = 1000,
        target_col: Optional[str] = None
    ) -> pd.DataFrame:
        """Generate synthetic data using a trained model.
        
        Args:
            model_type: Type of model to use.
            n_samples: Number of samples to generate.
            target_col: Target column name.
            
        Returns:
            Generated synthetic data.
        """
        if model_type not in self.trained_models:
            raise ValueError(f"Model {model_type} not trained. Please train the model first.")
        
        logger.info(f"Generating {n_samples} synthetic samples using {model_type} model...")
        
        model = self.trained_models[model_type]
        synthetic_data = model.generate(n_samples)
        
        logger.info(f"Generated {len(synthetic_data)} synthetic samples")
        
        return synthetic_data
    
    def evaluate_synthetic_data(
        self, 
        real_data: pd.DataFrame, 
        synthetic_data: pd.DataFrame,
        target_col: Optional[str] = None,
        metrics: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Evaluate synthetic data quality and privacy.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            target_col: Target column name.
            metrics: List of metrics to compute.
            
        Returns:
            Evaluation results.
        """
        logger.info("Evaluating synthetic data...")
        
        # Anonymize real data for fair comparison
        anonymized_real_data = self.data_processor.anonymize_data(real_data)
        
        # Evaluate
        results = self.evaluator.evaluate(
            anonymized_real_data, 
            synthetic_data, 
            target_col, 
            metrics
        )
        
        logger.info("Evaluation completed")
        
        return results
    
    def compare_models(
        self, 
        real_data: pd.DataFrame,
        model_types: Optional[List[str]] = None,
        target_col: Optional[str] = None,
        n_samples: int = 1000
    ) -> pd.DataFrame:
        """Compare multiple synthetic data generation models.
        
        Args:
            real_data: Real dataset.
            model_types: List of model types to compare.
            target_col: Target column name.
            n_samples: Number of samples to generate for evaluation.
            
        Returns:
            Comparison results DataFrame.
        """
        if model_types is None:
            model_types = list(self.models.keys())
        
        logger.info(f"Comparing models: {model_types}")
        
        # Anonymize real data
        anonymized_real_data = self.data_processor.anonymize_data(real_data)
        
        # Train and evaluate each model
        synthetic_datasets = {}
        
        for model_type in tqdm(model_types, desc="Training models"):
            try:
                # Train model
                model = self.train_model(anonymized_real_data, model_type, target_col, anonymize=False)
                
                # Generate synthetic data
                synthetic_data = model.generate(n_samples)
                synthetic_datasets[model_type] = synthetic_data
                
            except Exception as e:
                logger.error(f"Error training {model_type}: {e}")
                continue
        
        # Compare models
        comparison_results = self.evaluator.compare_models(
            anonymized_real_data, 
            synthetic_datasets, 
            target_col
        )
        
        logger.info("Model comparison completed")
        
        return comparison_results
    
    def generate_privacy_report(
        self, 
        real_data: pd.DataFrame, 
        synthetic_data: pd.DataFrame
    ) -> Dict[str, Any]:
        """Generate a comprehensive privacy report.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            
        Returns:
            Privacy report.
        """
        logger.info("Generating privacy report...")
        
        # Data quality metrics
        real_quality = self.data_processor.validate_data_quality(real_data)
        synthetic_quality = self.data_processor.validate_data_quality(synthetic_data)
        
        # Privacy evaluation
        privacy_results = self.evaluator.evaluate(real_data, synthetic_data, metrics=["privacy"])
        
        # Privacy report
        privacy_report = {
            "data_quality": {
                "real_data": real_quality,
                "synthetic_data": synthetic_quality,
            },
            "privacy_metrics": privacy_results.get("privacy", {}),
            "overall_privacy_score": privacy_results.get("overall_score", 0.0),
            "recommendations": self._generate_privacy_recommendations(privacy_results),
        }
        
        logger.info("Privacy report generated")
        
        return privacy_report
    
    def _generate_privacy_recommendations(self, privacy_results: Dict[str, Any]) -> List[str]:
        """Generate privacy recommendations based on evaluation results.
        
        Args:
            privacy_results: Privacy evaluation results.
            
        Returns:
            List of recommendations.
        """
        recommendations = []
        
        privacy_metrics = privacy_results.get("privacy", {})
        
        # Check mutual information
        mi_score = privacy_metrics.get("mutual_information", 0.0)
        if mi_score > 0.5:
            recommendations.append("High mutual information detected. Consider increasing privacy budget.")
        
        # Check privacy risk
        privacy_risk = privacy_metrics.get("privacy_risk", 0.0)
        if privacy_risk > 0.1:
            recommendations.append("High privacy risk detected. Consider k-anonymity with k > 5.")
        
        # Check overall score
        overall_score = privacy_results.get("overall_score", 0.0)
        if overall_score < 0.7:
            recommendations.append("Low overall privacy score. Consider using differential privacy.")
        
        if not recommendations:
            recommendations.append("Privacy metrics look good. Continue monitoring.")
        
        return recommendations
    
    def save_model(self, model_type: str, filepath: str) -> None:
        """Save a trained model.
        
        Args:
            model_type: Type of model to save.
            filepath: Path to save the model.
        """
        if model_type not in self.trained_models:
            raise ValueError(f"Model {model_type} not trained.")
        
        self.trained_models[model_type].save_model(filepath)
        logger.info(f"Model {model_type} saved to {filepath}")
    
    def load_model(self, model_type: str, filepath: str) -> None:
        """Load a trained model.
        
        Args:
            model_type: Type of model to load.
            filepath: Path to the saved model.
        """
        if model_type not in self.models:
            raise ValueError(f"Unknown model type: {model_type}")
        
        model_class = self.models[model_type]
        model = model_class(self.config.get("models", {}).get(model_type, {}))
        model.load_model(filepath)
        
        self.trained_models[model_type] = model
        logger.info(f"Model {model_type} loaded from {filepath}")
    
    def get_available_models(self) -> List[str]:
        """Get list of available model types.
        
        Returns:
            List of available model types.
        """
        return list(self.models.keys())
    
    def get_trained_models(self) -> List[str]:
        """Get list of trained model types.
        
        Returns:
            List of trained model types.
        """
        return list(self.trained_models.keys())
