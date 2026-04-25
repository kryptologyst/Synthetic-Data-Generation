"""Streamlit demo application for synthetic data generation."""

import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data.synthesizer import DataSynthesizer
from src.utils.config import load_config
from src.utils.logging import setup_logging
from src.utils.seeding import set_deterministic_seed
from src.viz.plotter import DataPlotter
from src.viz.explainer import ModelExplainer

# Configure logging
logger = setup_logging()

# Set page config
st.set_page_config(
    page_title="Synthetic Data Generation",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "synthesizer" not in st.session_state:
    st.session_state.synthesizer = None
if "real_data" not in st.session_state:
    st.session_state.real_data = None
if "synthetic_data" not in st.session_state:
    st.session_state.synthetic_data = None
if "evaluation_results" not in st.session_state:
    st.session_state.evaluation_results = None

def main():
    """Main application function."""
    
    # Header
    st.markdown('<h1 class="main-header">🔒 Synthetic Data Generation</h1>', unsafe_allow_html=True)
    st.markdown("**Privacy-preserving synthetic data generation for research and education**")
    
    # Disclaimer
    st.markdown("""
    <div class="warning-box">
    <strong>⚠️ Disclaimer:</strong> This is a research and educational demonstration tool. 
    It is not intended for production security operations or exploitation. 
    Generated synthetic data may not accurately represent real-world scenarios.
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("Configuration")
        
        # Data type selection
        data_type = st.selectbox(
            "Select Data Type",
            ["classification", "regression", "financial", "network", "healthcare"],
            help="Choose the type of synthetic data to generate"
        )
        
        # Sample size
        n_samples = st.slider(
            "Number of Samples",
            min_value=100,
            max_value=5000,
            value=1000,
            step=100,
            help="Number of samples to generate"
        )
        
        # Model selection
        model_type = st.selectbox(
            "Select Model",
            ["ctgan", "tvae", "gaussian_copula", "privacy_preserving"],
            help="Choose the synthetic data generation model"
        )
        
        # Privacy settings
        st.subheader("Privacy Settings")
        include_sensitive = st.checkbox(
            "Include Sensitive Information",
            value=False,
            help="Include sensitive fields (anonymized) for demonstration"
        )
        
        anonymize = st.checkbox(
            "Anonymize Data",
            value=True,
            help="Apply anonymization to sensitive data"
        )
        
        # Advanced settings
        with st.expander("Advanced Settings"):
            random_seed = st.number_input(
                "Random Seed",
                min_value=0,
                max_value=10000,
                value=42,
                help="Random seed for reproducibility"
            )
            
            epsilon = st.slider(
                "Privacy Budget (ε)",
                min_value=0.1,
                max_value=10.0,
                value=1.0,
                step=0.1,
                help="Differential privacy parameter"
            )
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["Data Generation", "Model Training", "Evaluation", "Visualization"])
    
    with tab1:
        data_generation_tab(data_type, n_samples, include_sensitive, random_seed)
    
    with tab2:
        model_training_tab(model_type, anonymize, epsilon)
    
    with tab3:
        evaluation_tab()
    
    with tab4:
        visualization_tab()

def data_generation_tab(data_type: str, n_samples: int, include_sensitive: bool, random_seed: int):
    """Data generation tab."""
    st.markdown('<h2 class="section-header">📊 Data Generation</h2>', unsafe_allow_html=True)
    
    # Initialize synthesizer
    if st.session_state.synthesizer is None:
        config = {
            "experiment": {"random_seed": random_seed},
            "privacy": {"epsilon": 1.0}
        }
        st.session_state.synthesizer = DataSynthesizer(config)
    
    # Generate sample data
    if st.button("Generate Sample Data", type="primary"):
        with st.spinner("Generating sample data..."):
            try:
                # Set deterministic seed
                set_deterministic_seed(random_seed)
                
                # Generate data
                real_data = st.session_state.synthesizer.generate_sample_data(
                    data_type=data_type,
                    n_samples=n_samples,
                    include_sensitive=include_sensitive
                )
                
                st.session_state.real_data = real_data
                
                st.success(f"Generated {len(real_data)} samples of {data_type} data")
                
            except Exception as e:
                st.error(f"Error generating data: {str(e)}")
                logger.error(f"Data generation error: {e}")
    
    # Display real data
    if st.session_state.real_data is not None:
        st.markdown("### Real Data Preview")
        
        # Data info
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Samples", len(st.session_state.real_data))
        with col2:
            st.metric("Features", len(st.session_state.real_data.columns))
        with col3:
            st.metric("Missing Values", st.session_state.real_data.isnull().sum().sum())
        with col4:
            st.metric("Data Type", data_type)
        
        # Data preview
        st.dataframe(st.session_state.real_data.head(10), use_container_width=True)
        
        # Data statistics
        st.markdown("### Data Statistics")
        st.dataframe(st.session_state.real_data.describe(), use_container_width=True)
        
        # Data distribution
        st.markdown("### Data Distribution")
        numerical_cols = st.session_state.real_data.select_dtypes(include=['number']).columns
        
        if len(numerical_cols) > 0:
            selected_cols = st.multiselect(
                "Select columns to plot",
                numerical_cols,
                default=numerical_cols[:3]
            )
            
            if selected_cols:
                fig = px.histogram(
                    st.session_state.real_data[selected_cols],
                    title="Data Distribution"
                )
                st.plotly_chart(fig, use_container_width=True)

def model_training_tab(model_type: str, anonymize: bool, epsilon: float):
    """Model training tab."""
    st.markdown('<h2 class="section-header">🤖 Model Training</h2>', unsafe_allow_html=True)
    
    if st.session_state.real_data is None:
        st.warning("Please generate sample data first in the Data Generation tab.")
        return
    
    # Update config
    if st.session_state.synthesizer:
        st.session_state.synthesizer.config["privacy"]["epsilon"] = epsilon
    
    # Train model
    if st.button("Train Model", type="primary"):
        with st.spinner(f"Training {model_type} model..."):
            try:
                # Determine target column
                target_col = None
                if "target" in st.session_state.real_data.columns:
                    target_col = "target"
                elif "default" in st.session_state.real_data.columns:
                    target_col = "default"
                elif "anomaly" in st.session_state.real_data.columns:
                    target_col = "anomaly"
                elif "disease_risk" in st.session_state.real_data.columns:
                    target_col = "disease_risk"
                
                # Train model
                model = st.session_state.synthesizer.train_model(
                    data=st.session_state.real_data,
                    model_type=model_type,
                    target_col=target_col,
                    anonymize=anonymize
                )
                
                st.success(f"{model_type.upper()} model trained successfully!")
                
                # Generate synthetic data
                with st.spinner("Generating synthetic data..."):
                    synthetic_data = st.session_state.synthesizer.generate_synthetic_data(
                        model_type=model_type,
                        n_samples=len(st.session_state.real_data)
                    )
                    
                    st.session_state.synthetic_data = synthetic_data
                    st.success(f"Generated {len(synthetic_data)} synthetic samples")
                
            except Exception as e:
                st.error(f"Error training model: {str(e)}")
                logger.error(f"Model training error: {e}")
    
    # Display synthetic data
    if st.session_state.synthetic_data is not None:
        st.markdown("### Synthetic Data Preview")
        
        # Data info
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Samples", len(st.session_state.synthetic_data))
        with col2:
            st.metric("Features", len(st.session_state.synthetic_data.columns))
        with col3:
            st.metric("Missing Values", st.session_state.synthetic_data.isnull().sum().sum())
        with col4:
            st.metric("Model", model_type.upper())
        
        # Data preview
        st.dataframe(st.session_state.synthetic_data.head(10), use_container_width=True)
        
        # Data statistics
        st.markdown("### Synthetic Data Statistics")
        st.dataframe(st.session_state.synthetic_data.describe(), use_container_width=True)

def evaluation_tab():
    """Evaluation tab."""
    st.markdown('<h2 class="section-header">📈 Evaluation</h2>', unsafe_allow_html=True)
    
    if st.session_state.real_data is None or st.session_state.synthetic_data is None:
        st.warning("Please generate both real and synthetic data first.")
        return
    
    # Evaluate synthetic data
    if st.button("Evaluate Synthetic Data", type="primary"):
        with st.spinner("Evaluating synthetic data..."):
            try:
                # Determine target column
                target_col = None
                if "target" in st.session_state.real_data.columns:
                    target_col = "target"
                elif "default" in st.session_state.real_data.columns:
                    target_col = "default"
                elif "anomaly" in st.session_state.real_data.columns:
                    target_col = "anomaly"
                elif "disease_risk" in st.session_state.real_data.columns:
                    target_col = "disease_risk"
                
                # Evaluate
                evaluation_results = st.session_state.synthesizer.evaluate_synthetic_data(
                    real_data=st.session_state.real_data,
                    synthetic_data=st.session_state.synthetic_data,
                    target_col=target_col
                )
                
                st.session_state.evaluation_results = evaluation_results
                st.success("Evaluation completed successfully!")
                
            except Exception as e:
                st.error(f"Error during evaluation: {str(e)}")
                logger.error(f"Evaluation error: {e}")
    
    # Display evaluation results
    if st.session_state.evaluation_results is not None:
        results = st.session_state.evaluation_results
        
        # Overall score
        st.markdown("### Overall Evaluation Score")
        overall_score = results.get("overall_score", 0.0)
        
        # Color code the score
        if overall_score >= 0.8:
            score_color = "green"
            score_text = "Excellent"
        elif overall_score >= 0.6:
            score_color = "orange"
            score_text = "Good"
        else:
            score_color = "red"
            score_text = "Needs Improvement"
        
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="color: {score_color};">{overall_score:.3f} - {score_text}</h3>
        </div>
        """, unsafe_allow_html=True)
        
        # Privacy metrics
        if "privacy" in results:
            st.markdown("### Privacy Metrics")
            privacy_metrics = results["privacy"]
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric(
                    "Mutual Information",
                    f"{privacy_metrics.get('mutual_information', 0.0):.3f}",
                    help="Lower is better for privacy"
                )
            with col2:
                st.metric(
                    "Privacy Risk",
                    f"{privacy_metrics.get('privacy_risk', 0.0):.3f}",
                    help="Lower is better for privacy"
                )
        
        # Statistical metrics
        if "statistical" in results:
            st.markdown("### Statistical Metrics")
            statistical_metrics = results["statistical"]
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(
                    "KS Test (Mean)",
                    f"{statistical_metrics.get('ks_mean', 0.0):.3f}",
                    help="Lower is better"
                )
            with col2:
                st.metric(
                    "Chi-Square (Mean)",
                    f"{statistical_metrics.get('chi2_mean', 0.0):.3f}",
                    help="Lower is better"
                )
            with col3:
                st.metric(
                    "Correlation Difference",
                    f"{statistical_metrics.get('correlation_difference', 0.0):.3f}",
                    help="Lower is better"
                )
        
        # Utility metrics
        if "utility" in results:
            st.markdown("### Utility Metrics")
            utility_metrics = results["utility"]
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(
                    "Data Quality",
                    f"{utility_metrics.get('data_quality', 0.0):.3f}",
                    help="Higher is better"
                )
            with col2:
                st.metric(
                    "Synthetic Accuracy",
                    f"{utility_metrics.get('synthetic_accuracy', 0.0):.3f}",
                    help="Higher is better"
                )
            with col3:
                st.metric(
                    "Real Accuracy",
                    f"{utility_metrics.get('real_accuracy', 0.0):.3f}",
                    help="Higher is better"
                )

def visualization_tab():
    """Visualization tab."""
    st.markdown('<h2 class="section-header">📊 Visualization</h2>', unsafe_allow_html=True)
    
    if st.session_state.real_data is None or st.session_state.synthetic_data is None:
        st.warning("Please generate both real and synthetic data first.")
        return
    
    # Initialize plotter
    plotter = DataPlotter()
    
    # Data comparison
    st.markdown("### Data Comparison")
    
    # Select columns for comparison
    numerical_cols = st.session_state.real_data.select_dtypes(include=['number']).columns
    selected_cols = st.multiselect(
        "Select columns for comparison",
        numerical_cols,
        default=numerical_cols[:3] if len(numerical_cols) >= 3 else numerical_cols
    )
    
    if selected_cols:
        # Create comparison plot
        fig = plotter.plot_data_comparison(
            st.session_state.real_data,
            st.session_state.synthetic_data,
            columns=selected_cols
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Correlation comparison
    st.markdown("### Correlation Comparison")
    corr_fig = plotter.plot_correlation_comparison(
        st.session_state.real_data,
        st.session_state.synthetic_data
    )
    st.plotly_chart(corr_fig, use_container_width=True)
    
    # Evaluation metrics visualization
    if st.session_state.evaluation_results is not None:
        st.markdown("### Evaluation Metrics")
        metrics_fig = plotter.plot_evaluation_metrics(st.session_state.evaluation_results)
        st.plotly_chart(metrics_fig, use_container_width=True)
    
    # Model explainability
    st.markdown("### Model Explainability")
    
    if st.button("Generate Explanation Report"):
        with st.spinner("Generating explanation report..."):
            try:
                explainer = ModelExplainer()
                
                # Determine target column
                target_col = None
                if "target" in st.session_state.real_data.columns:
                    target_col = "target"
                elif "default" in st.session_state.real_data.columns:
                    target_col = "default"
                elif "anomaly" in st.session_state.real_data.columns:
                    target_col = "anomaly"
                elif "disease_risk" in st.session_state.real_data.columns:
                    target_col = "disease_risk"
                
                # Generate report
                report = explainer.generate_explanation_report(
                    st.session_state.real_data,
                    st.session_state.synthetic_data,
                    target_col
                )
                
                st.text_area("Explanation Report", report, height=400)
                
            except Exception as e:
                st.error(f"Error generating explanation report: {str(e)}")
                logger.error(f"Explanation error: {e}")

if __name__ == "__main__":
    main()
