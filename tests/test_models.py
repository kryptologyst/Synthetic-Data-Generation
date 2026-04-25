"""Tests for synthetic data generation models."""

import pytest
import pandas as pd
import numpy as np

from src.models import CTGANGenerator, TVAEGenerator, GaussianCopulaGenerator, PrivacyPreservingGenerator


class TestCTGANGenerator:
    """Test CTGAN generator."""
    
    def test_initialization(self):
        """Test model initialization."""
        generator = CTGANGenerator()
        assert generator.config is not None
        assert not generator.is_fitted
    
    def test_fit_and_generate(self):
        """Test model training and generation."""
        # Create sample data
        data = pd.DataFrame({
            'feature_1': np.random.normal(0, 1, 100),
            'feature_2': np.random.normal(0, 1, 100),
            'target': np.random.randint(0, 2, 100)
        })
        
        generator = CTGANGenerator()
        
        # Fit model
        generator.fit(data)
        assert generator.is_fitted
        
        # Generate synthetic data
        synthetic_data = generator.generate(50)
        assert len(synthetic_data) == 50
        assert list(synthetic_data.columns) == list(data.columns)
    
    def test_metadata(self):
        """Test metadata generation."""
        data = pd.DataFrame({
            'feature_1': np.random.normal(0, 1, 100),
            'feature_2': np.random.normal(0, 1, 100),
            'target': np.random.randint(0, 2, 100)
        })
        
        generator = CTGANGenerator()
        generator.fit(data)
        
        metadata = generator.get_metadata()
        assert metadata['model_type'] == 'CTGAN'
        assert metadata['n_samples'] == 100
        assert metadata['n_features'] == 3


class TestTVAEGenerator:
    """Test TVAE generator."""
    
    def test_initialization(self):
        """Test model initialization."""
        generator = TVAEGenerator()
        assert generator.config is not None
        assert not generator.is_fitted
    
    def test_fit_and_generate(self):
        """Test model training and generation."""
        # Create sample data
        data = pd.DataFrame({
            'feature_1': np.random.normal(0, 1, 100),
            'feature_2': np.random.normal(0, 1, 100),
            'target': np.random.randint(0, 2, 100)
        })
        
        generator = TVAEGenerator()
        
        # Fit model
        generator.fit(data)
        assert generator.is_fitted
        
        # Generate synthetic data
        synthetic_data = generator.generate(50)
        assert len(synthetic_data) == 50
        assert list(synthetic_data.columns) == list(data.columns)
    
    def test_metadata(self):
        """Test metadata generation."""
        data = pd.DataFrame({
            'feature_1': np.random.normal(0, 1, 100),
            'feature_2': np.random.normal(0, 1, 100),
            'target': np.random.randint(0, 2, 100)
        })
        
        generator = TVAEGenerator()
        generator.fit(data)
        
        metadata = generator.get_metadata()
        assert metadata['model_type'] == 'TVAE'
        assert metadata['n_samples'] == 100
        assert metadata['n_features'] == 3


class TestGaussianCopulaGenerator:
    """Test Gaussian Copula generator."""
    
    def test_initialization(self):
        """Test model initialization."""
        generator = GaussianCopulaGenerator()
        assert generator.config is not None
        assert not generator.is_fitted
    
    def test_fit_and_generate(self):
        """Test model training and generation."""
        # Create sample data
        data = pd.DataFrame({
            'feature_1': np.random.normal(0, 1, 100),
            'feature_2': np.random.normal(0, 1, 100),
            'target': np.random.randint(0, 2, 100)
        })
        
        generator = GaussianCopulaGenerator()
        
        # Fit model
        generator.fit(data)
        assert generator.is_fitted
        
        # Generate synthetic data
        synthetic_data = generator.generate(50)
        assert len(synthetic_data) == 50
        assert list(synthetic_data.columns) == list(data.columns)
    
    def test_metadata(self):
        """Test metadata generation."""
        data = pd.DataFrame({
            'feature_1': np.random.normal(0, 1, 100),
            'feature_2': np.random.normal(0, 1, 100),
            'target': np.random.randint(0, 2, 100)
        })
        
        generator = GaussianCopulaGenerator()
        generator.fit(data)
        
        metadata = generator.get_metadata()
        assert metadata['model_type'] == 'GaussianCopula'
        assert metadata['n_samples'] == 100
        assert metadata['n_features'] == 3


class TestPrivacyPreservingGenerator:
    """Test Privacy-Preserving generator."""
    
    def test_initialization(self):
        """Test model initialization."""
        generator = PrivacyPreservingGenerator()
        assert generator.config is not None
        assert not generator.is_fitted
    
    def test_fit_and_generate(self):
        """Test model training and generation."""
        # Create sample data
        data = pd.DataFrame({
            'feature_1': np.random.normal(0, 1, 100),
            'feature_2': np.random.normal(0, 1, 100),
            'target': np.random.randint(0, 2, 100)
        })
        
        generator = PrivacyPreservingGenerator()
        
        # Fit model
        generator.fit(data)
        assert generator.is_fitted
        
        # Generate synthetic data
        synthetic_data = generator.generate(50)
        assert len(synthetic_data) == 50
    
    def test_privacy_budget(self):
        """Test privacy budget tracking."""
        generator = PrivacyPreservingGenerator()
        
        # Check initial budget
        budget = generator.get_privacy_budget()
        assert budget['budget_used'] == 0.0
        
        # Generate data to use budget
        data = pd.DataFrame({
            'feature_1': np.random.normal(0, 1, 100),
            'feature_2': np.random.normal(0, 1, 100),
            'target': np.random.randint(0, 2, 100)
        })
        
        generator.fit(data)
        generator.generate(50)
        
        # Check budget usage
        budget = generator.get_privacy_budget()
        assert budget['budget_used'] > 0.0
    
    def test_reset_privacy_budget(self):
        """Test privacy budget reset."""
        generator = PrivacyPreservingGenerator()
        
        # Use some budget
        data = pd.DataFrame({
            'feature_1': np.random.normal(0, 1, 100),
            'feature_2': np.random.normal(0, 1, 100),
            'target': np.random.randint(0, 2, 100)
        })
        
        generator.fit(data)
        generator.generate(50)
        
        # Reset budget
        generator.reset_privacy_budget()
        
        # Check budget is reset
        budget = generator.get_privacy_budget()
        assert budget['budget_used'] == 0.0


if __name__ == "__main__":
    pytest.main([__file__])
