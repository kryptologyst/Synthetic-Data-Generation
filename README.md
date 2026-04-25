# Synthetic Data Generation

A privacy-preserving synthetic data generation framework for research and education, focusing on privacy protection and data utility.

## Overview

This project provides a comprehensive framework for generating synthetic data while preserving privacy through various techniques including differential privacy, k-anonymity, and advanced generative models. It is designed for research and educational purposes, not for production security operations.

## Features

- **Multiple Generation Methods**: CTGAN, TVAE, Gaussian Copula, and Privacy-Preserving models
- **Privacy Protection**: Differential privacy, k-anonymity, and data anonymization
- **Comprehensive Evaluation**: Privacy metrics, statistical tests, and utility assessment
- **Interactive Demo**: Streamlit-based web interface for experimentation
- **Model Explainability**: Feature importance analysis and privacy risk assessment
- **Production Ready**: Clean code structure, configuration management, and logging

## Installation

### Prerequisites

- Python 3.10+
- pip or conda

### Install Dependencies

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Synthetic-Data-Generation.git
cd Synthetic-Data-Generation

# Install dependencies
pip install -r requirements.txt

# Or install in development mode
pip install -e .
```

### Optional Dependencies

```bash
# For development
pip install -e ".[dev]"

# For tracking experiments
pip install -e ".[tracking]"

# For serving models
pip install -e ".[serving]"
```

## Quick Start

### 1. Generate Sample Data

```python
from src.data.synthesizer import DataSynthesizer

# Initialize synthesizer
synthesizer = DataSynthesizer()

# Generate sample data
real_data = synthesizer.generate_sample_data(
    data_type="financial",
    n_samples=1000,
    include_sensitive=False
)
```

### 2. Train a Model

```python
# Train CTGAN model
model = synthesizer.train_model(
    data=real_data,
    model_type="ctgan",
    target_col="default",
    anonymize=True
)

# Generate synthetic data
synthetic_data = synthesizer.generate_synthetic_data(
    model_type="ctgan",
    n_samples=1000
)
```

### 3. Evaluate Results

```python
# Evaluate synthetic data
results = synthesizer.evaluate_synthetic_data(
    real_data=real_data,
    synthetic_data=synthetic_data,
    target_col="default"
)

print(f"Overall Score: {results['overall_score']:.3f}")
```

### 4. Run Interactive Demo

```bash
# Start the Streamlit demo
python scripts/run_demo.py

# Or run directly with streamlit
streamlit run demo/app.py
```

## Usage

### Command Line Interface

#### Training Models

```bash
# Train a CTGAN model on financial data
python scripts/train.py \
    --data-type financial \
    --model ctgan \
    --n-samples 1000 \
    --output-dir outputs

# Train with custom configuration
python scripts/train.py \
    --config configs/custom.yaml \
    --data-type classification \
    --model tvae \
    --verbose
```

#### Evaluating Models

```bash
# Evaluate synthetic data
python scripts/evaluate.py \
    --real-data data/real_data.csv \
    --synthetic-data data/synthetic_data.csv \
    --target-col target \
    --output-dir outputs
```

#### Running Demo

```bash
# Run demo on default port
python scripts/run_demo.py

# Run demo on custom port
python scripts/run_demo.py --port 8080

# Share demo publicly
python scripts/run_demo.py --share
```

### Python API

#### Data Generation

```python
from src.data.synthesizer import DataSynthesizer

synthesizer = DataSynthesizer()

# Generate different types of data
classification_data = synthesizer.generate_sample_data("classification")
financial_data = synthesizer.generate_sample_data("financial")
network_data = synthesizer.generate_sample_data("network")
healthcare_data = synthesizer.generate_sample_data("healthcare")
```

#### Model Training and Generation

```python
# Train multiple models
models = ["ctgan", "tvae", "gaussian_copula", "privacy_preserving"]

for model_type in models:
    model = synthesizer.train_model(real_data, model_type)
    synthetic_data = synthesizer.generate_synthetic_data(model_type)
    
    # Evaluate
    results = synthesizer.evaluate_synthetic_data(real_data, synthetic_data)
    print(f"{model_type}: {results['overall_score']:.3f}")
```

#### Model Comparison

```python
# Compare multiple models
comparison_results = synthesizer.compare_models(
    real_data=real_data,
    model_types=["ctgan", "tvae", "gaussian_copula"],
    target_col="target"
)

print(comparison_results)
```

## Configuration

The project uses YAML configuration files. See `configs/default.yaml` for available options:

```yaml
# Data settings
data:
  n_samples: 1000
  n_features: 10
  n_informative: 5
  n_classes: 2

# Privacy settings
privacy:
  epsilon: 1.0
  delta: 1e-5
  k_anonymity: 5

# Model settings
models:
  ctgan:
    epochs: 100
    batch_size: 500
    generator_lr: 2e-4
```

## Data Types

The framework supports various data types:

- **Classification**: Binary and multi-class classification datasets
- **Regression**: Continuous target variables
- **Financial**: Credit scoring, loan default prediction
- **Network**: Network traffic analysis, anomaly detection
- **Healthcare**: Medical records, disease risk prediction

## Privacy Protection

### Differential Privacy

```python
from src.models.privacy_preserving import PrivacyPreservingGenerator

# Initialize with privacy budget
generator = PrivacyPreservingGenerator({
    "epsilon": 1.0,
    "delta": 1e-5
})

# Generate privacy-preserving data
synthetic_data = generator.fit(real_data).generate(1000)
```

### Data Anonymization

```python
from src.data.processor import DataProcessor

processor = DataProcessor()

# Anonymize sensitive data
anonymized_data = processor.anonymize_data(
    data=real_data,
    anonymization_level="high"
)
```

### K-Anonymity

```python
from src.eval.metrics import PrivacyMetrics

privacy_metrics = PrivacyMetrics()

# Calculate k-anonymity risk
risk_score = privacy_metrics.privacy_risk_score(synthetic_data, k=5)
```

## Evaluation Metrics

### Privacy Metrics

- **Mutual Information**: Measures information leakage
- **Privacy Risk Score**: K-anonymity based risk assessment
- **Re-identification Risk**: Probability of re-identification

### Statistical Metrics

- **Kolmogorov-Smirnov Test**: Distribution similarity
- **Chi-Square Test**: Categorical variable similarity
- **Correlation Difference**: Relationship preservation

### Utility Metrics

- **Data Quality Score**: Overall data quality assessment
- **Downstream Task Performance**: ML model performance
- **Feature Importance**: Importance preservation

## Model Explainability

### Feature Importance Analysis

```python
from src.viz.explainer import ModelExplainer

explainer = ModelExplainer()

# Explain feature importance differences
importance_explanation = explainer.explain_feature_importance(
    real_data, synthetic_data, target_col="target"
)
```

### Privacy Risk Assessment

```python
# Analyze privacy risks
privacy_risks = explainer.explain_privacy_risks(synthetic_data)

# Generate comprehensive report
report = explainer.generate_explanation_report(real_data, synthetic_data)
```

## Visualization

### Data Comparison

```python
from src.viz.plotter import DataPlotter

plotter = DataPlotter()

# Compare real vs synthetic data
fig = plotter.plot_data_comparison(real_data, synthetic_data)
fig.show()

# Correlation comparison
corr_fig = plotter.plot_correlation_comparison(real_data, synthetic_data)
corr_fig.show()
```

### Evaluation Dashboard

```python
# Create comprehensive dashboard
dashboard = plotter.create_dashboard(
    real_data, synthetic_data, evaluation_results
)
dashboard.show()
```

## Project Structure

```
synthetic-data-generation/
├── src/                    # Source code
│   ├── data/              # Data processing
│   ├── models/            # Generation models
│   ├── eval/              # Evaluation metrics
│   ├── viz/               # Visualization
│   └── utils/             # Utilities
├── configs/               # Configuration files
├── scripts/               # Command-line scripts
├── demo/                  # Streamlit demo
├── tests/                 # Unit tests
├── assets/                # Generated assets
├── data/                  # Data directory
├── outputs/               # Output directory
├── requirements.txt       # Dependencies
├── pyproject.toml        # Project configuration
└── README.md             # This file
```

## Development

### Setup Development Environment

```bash
# Install development dependencies
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install

# Run tests
pytest

# Run linting
black src/
ruff src/
mypy src/
```

### Adding New Models

1. Create a new model class inheriting from `BaseSyntheticDataGenerator`
2. Implement required methods: `fit()`, `generate()`, `get_metadata()`
3. Add to the models registry in `DataSynthesizer`
4. Update configuration schema
5. Add tests

### Adding New Metrics

1. Create metric class in `src/eval/metrics.py`
2. Implement calculation methods
3. Add to `SyntheticDataEvaluator`
4. Update visualization tools
5. Add tests

## Testing

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_models.py

# Run with coverage
pytest --cov=src

# Run linting
black --check src/
ruff src/
mypy src/
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Run linting and tests
6. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Disclaimer

**Important**: This is a research and educational demonstration tool. It is not intended for production security operations or exploitation. The generated synthetic data may not accurately represent real-world scenarios and should not be used for critical decision-making without proper validation.

## Acknowledgments

- [SDV](https://github.com/sdv-dev/SDV) for synthetic data generation libraries
- [CTGAN](https://github.com/sdv-dev/CTGAN) for conditional tabular GAN implementation
- [Diffprivlib](https://github.com/IBM/differential-privacy-library) for differential privacy
- [Streamlit](https://streamlit.io/) for the interactive demo interface

## Contact

For questions and support, please open an issue on GitHub or contact the development team.

---

**Repository**: [github.com/kryptologyst](https://github.com/kryptologyst)
# Synthetic-Data-Generation
