"""Tests for data processing and generation."""

import pytest
import pandas as pd
import numpy as np

from src.data.generator import DataGenerator
from src.data.processor import DataProcessor
from src.data.synthesizer import DataSynthesizer


class TestDataGenerator:
    """Test data generator."""
    
    def test_initialization(self):
        """Test generator initialization."""
        generator = DataGenerator()
        assert generator.config is not None
    
    def test_generate_classification_data(self):
        """Test classification data generation."""
        generator = DataGenerator()
        
        data = generator.generate_classification_data(n_samples=100)
        
        assert len(data) == 100
        assert 'target' in data.columns
        assert data['target'].nunique() == 2
    
    def test_generate_regression_data(self):
        """Test regression data generation."""
        generator = DataGenerator()
        
        data = generator.generate_regression_data(n_samples=100)
        
        assert len(data) == 100
        assert 'target' in data.columns
        assert data['target'].dtype in ['float64', 'int64']
    
    def test_generate_financial_data(self):
        """Test financial data generation."""
        generator = DataGenerator()
        
        data = generator.generate_financial_data(n_samples=100)
        
        assert len(data) == 100
        assert 'default' in data.columns
        assert 'income' in data.columns
        assert 'age' in data.columns
    
    def test_generate_network_data(self):
        """Test network data generation."""
        generator = DataGenerator()
        
        data = generator.generate_network_data(n_samples=100)
        
        assert len(data) == 100
        assert 'anomaly' in data.columns
        assert 'packet_count' in data.columns
        assert 'protocol' in data.columns
    
    def test_generate_healthcare_data(self):
        """Test healthcare data generation."""
        generator = DataGenerator()
        
        data = generator.generate_healthcare_data(n_samples=100)
        
        assert len(data) == 100
        assert 'disease_risk' in data.columns
        assert 'age' in data.columns
        assert 'bmi' in data.columns


class TestDataProcessor:
    """Test data processor."""
    
    def test_initialization(self):
        """Test processor initialization."""
        processor = DataProcessor()
        assert processor.config is not None
        assert processor.privacy_engine is not None
    
    def test_preprocess_data(self):
        """Test data preprocessing."""
        processor = DataProcessor()
        
        # Create data with missing values
        data = pd.DataFrame({
            'feature_1': [1, 2, np.nan, 4, 5],
            'feature_2': ['a', 'b', 'c', np.nan, 'e'],
            'target': [0, 1, 0, 1, 0]
        })
        
        processed_data = processor.preprocess_data(data, target_col='target')
        
        assert len(processed_data) == 5
        assert processed_data.isnull().sum().sum() == 0
    
    def test_anonymize_data(self):
        """Test data anonymization."""
        processor = DataProcessor()
        
        # Create data with sensitive information
        data = pd.DataFrame({
            'email': ['user1@example.com', 'user2@example.com', 'user3@example.com'],
            'ip': ['192.168.1.1', '192.168.1.2', '192.168.1.3'],
            'value': [1, 2, 3]
        })
        
        anonymized_data = processor.anonymize_data(data, anonymization_level='medium')
        
        assert len(anonymized_data) == 3
        assert 'value' in anonymized_data.columns
    
    def test_validate_data_quality(self):
        """Test data quality validation."""
        processor = DataProcessor()
        
        # Create test data
        data = pd.DataFrame({
            'feature_1': [1, 2, 3, 4, 5],
            'feature_2': ['a', 'b', 'c', 'd', 'e'],
            'target': [0, 1, 0, 1, 0]
        })
        
        quality_metrics = processor.validate_data_quality(data)
        
        assert 'n_samples' in quality_metrics
        assert 'n_features' in quality_metrics
        assert 'missing_values' in quality_metrics
        assert quality_metrics['n_samples'] == 5
        assert quality_metrics['n_features'] == 3


class TestDataSynthesizer:
    """Test data synthesizer."""
    
    def test_initialization(self):
        """Test synthesizer initialization."""
        synthesizer = DataSynthesizer()
        assert synthesizer.config is not None
        assert synthesizer.data_generator is not None
        assert synthesizer.data_processor is not None
        assert synthesizer.evaluator is not None
    
    def test_generate_sample_data(self):
        """Test sample data generation."""
        synthesizer = DataSynthesizer()
        
        data = synthesizer.generate_sample_data(
            data_type="classification",
            n_samples=100
        )
        
        assert len(data) == 100
        assert 'target' in data.columns
    
    def test_train_model(self):
        """Test model training."""
        synthesizer = DataSynthesizer()
        
        # Generate sample data
        real_data = synthesizer.generate_sample_data(
            data_type="classification",
            n_samples=100
        )
        
        # Train model
        model = synthesizer.train_model(
            data=real_data,
            model_type="gaussian_copula",
            target_col="target"
        )
        
        assert model.is_fitted
        assert "gaussian_copula" in synthesizer.get_trained_models()
    
    def test_generate_synthetic_data(self):
        """Test synthetic data generation."""
        synthesizer = DataSynthesizer()
        
        # Generate sample data
        real_data = synthesizer.generate_sample_data(
            data_type="classification",
            n_samples=100
        )
        
        # Train model
        synthesizer.train_model(
            data=real_data,
            model_type="gaussian_copula",
            target_col="target"
        )
        
        # Generate synthetic data
        synthetic_data = synthesizer.generate_synthetic_data(
            model_type="gaussian_copula",
            n_samples=50
        )
        
        assert len(synthetic_data) == 50
        assert list(synthetic_data.columns) == list(real_data.columns)
    
    def test_evaluate_synthetic_data(self):
        """Test synthetic data evaluation."""
        synthesizer = DataSynthesizer()
        
        # Generate sample data
        real_data = synthesizer.generate_sample_data(
            data_type="classification",
            n_samples=100
        )
        
        # Train model
        synthesizer.train_model(
            data=real_data,
            model_type="gaussian_copula",
            target_col="target"
        )
        
        # Generate synthetic data
        synthetic_data = synthesizer.generate_synthetic_data(
            model_type="gaussian_copula",
            n_samples=100
        )
        
        # Evaluate
        results = synthesizer.evaluate_synthetic_data(
            real_data=real_data,
            synthetic_data=synthetic_data,
            target_col="target"
        )
        
        assert 'overall_score' in results
        assert 'privacy' in results
        assert 'statistical' in results
        assert 'utility' in results
    
    def test_compare_models(self):
        """Test model comparison."""
        synthesizer = DataSynthesizer()
        
        # Generate sample data
        real_data = synthesizer.generate_sample_data(
            data_type="classification",
            n_samples=100
        )
        
        # Compare models
        comparison_results = synthesizer.compare_models(
            real_data=real_data,
            model_types=["gaussian_copula", "privacy_preserving"],
            target_col="target",
            n_samples=50
        )
        
        assert len(comparison_results) > 0
        assert 'model' in comparison_results.columns
        assert 'overall_score' in comparison_results.columns
    
    def test_generate_privacy_report(self):
        """Test privacy report generation."""
        synthesizer = DataSynthesizer()
        
        # Generate sample data
        real_data = synthesizer.generate_sample_data(
            data_type="classification",
            n_samples=100
        )
        
        # Train model
        synthesizer.train_model(
            data=real_data,
            model_type="gaussian_copula",
            target_col="target"
        )
        
        # Generate synthetic data
        synthetic_data = synthesizer.generate_synthetic_data(
            model_type="gaussian_copula",
            n_samples=100
        )
        
        # Generate privacy report
        privacy_report = synthesizer.generate_privacy_report(
            real_data=real_data,
            synthetic_data=synthetic_data
        )
        
        assert 'data_quality' in privacy_report
        assert 'privacy_metrics' in privacy_report
        assert 'overall_privacy_score' in privacy_report
        assert 'recommendations' in privacy_report


if __name__ == "__main__":
    pytest.main([__file__])
