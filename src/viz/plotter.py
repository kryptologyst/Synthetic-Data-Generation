"""Data visualization utilities for synthetic data generation."""

import logging
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns

logger = logging.getLogger(__name__)


class DataPlotter:
    """Data visualization utilities for synthetic data analysis."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """Initialize data plotter.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config or {}
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def plot_data_comparison(
        self, 
        real_data: pd.DataFrame, 
        synthetic_data: pd.DataFrame,
        columns: Optional[List[str]] = None,
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Plot comparison between real and synthetic data.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            columns: Columns to plot.
            save_path: Path to save the plot.
            
        Returns:
            Plotly figure.
        """
        if columns is None:
            columns = real_data.select_dtypes(include=[np.number]).columns[:6].tolist()
        
        # Create subplots
        n_cols = min(3, len(columns))
        n_rows = (len(columns) + n_cols - 1) // n_cols
        
        fig = make_subplots(
            rows=n_rows, 
            cols=n_cols,
            subplot_titles=columns,
            vertical_spacing=0.1
        )
        
        for i, col in enumerate(columns):
            row = i // n_cols + 1
            col_idx = i % n_cols + 1
            
            # Add histograms
            fig.add_trace(
                go.Histogram(
                    x=real_data[col],
                    name=f"Real {col}",
                    opacity=0.7,
                    nbinsx=30
                ),
                row=row, col=col_idx
            )
            
            fig.add_trace(
                go.Histogram(
                    x=synthetic_data[col],
                    name=f"Synthetic {col}",
                    opacity=0.7,
                    nbinsx=30
                ),
                row=row, col=col_idx
            )
        
        fig.update_layout(
            title="Real vs Synthetic Data Comparison",
            height=300 * n_rows,
            showlegend=True
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Plot saved to {save_path}")
        
        return fig
    
    def plot_correlation_comparison(
        self, 
        real_data: pd.DataFrame, 
        synthetic_data: pd.DataFrame,
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Plot correlation matrix comparison.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            save_path: Path to save the plot.
            
        Returns:
            Plotly figure.
        """
        # Get numerical columns
        numerical_cols = real_data.select_dtypes(include=[np.number]).columns
        numerical_cols = [col for col in numerical_cols if col in synthetic_data.columns]
        
        if len(numerical_cols) < 2:
            logger.warning("Not enough numerical columns for correlation plot")
            return go.Figure()
        
        # Calculate correlation matrices
        real_corr = real_data[numerical_cols].corr()
        synthetic_corr = synthetic_data[numerical_cols].corr()
        
        # Create subplots
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=["Real Data", "Synthetic Data"],
            specs=[[{"type": "heatmap"}, {"type": "heatmap"}]]
        )
        
        # Real data correlation
        fig.add_trace(
            go.Heatmap(
                z=real_corr.values,
                x=real_corr.columns,
                y=real_corr.columns,
                colorscale="RdBu",
                zmid=0,
                showscale=False
            ),
            row=1, col=1
        )
        
        # Synthetic data correlation
        fig.add_trace(
            go.Heatmap(
                z=synthetic_corr.values,
                x=synthetic_corr.columns,
                y=synthetic_corr.columns,
                colorscale="RdBu",
                zmid=0,
                showscale=True
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title="Correlation Matrix Comparison",
            height=500
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Correlation plot saved to {save_path}")
        
        return fig
    
    def plot_evaluation_metrics(
        self, 
        evaluation_results: Dict[str, Any],
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Plot evaluation metrics.
        
        Args:
            evaluation_results: Evaluation results dictionary.
            save_path: Path to save the plot.
            
        Returns:
            Plotly figure.
        """
        # Extract metrics
        metrics_data = []
        
        # Privacy metrics
        if "privacy" in evaluation_results:
            for metric, value in evaluation_results["privacy"].items():
                metrics_data.append({
                    "Category": "Privacy",
                    "Metric": metric,
                    "Value": value
                })
        
        # Statistical metrics
        if "statistical" in evaluation_results:
            for metric, value in evaluation_results["statistical"].items():
                if isinstance(value, dict):
                    for sub_metric, sub_value in value.items():
                        metrics_data.append({
                            "Category": "Statistical",
                            "Metric": f"{metric}_{sub_metric}",
                            "Value": sub_value
                        })
                else:
                    metrics_data.append({
                        "Category": "Statistical",
                        "Metric": metric,
                        "Value": value
                    })
        
        # Utility metrics
        if "utility" in evaluation_results:
            for metric, value in evaluation_results["utility"].items():
                metrics_data.append({
                    "Category": "Utility",
                    "Metric": metric,
                    "Value": value
                })
        
        if not metrics_data:
            logger.warning("No metrics data found")
            return go.Figure()
        
        df_metrics = pd.DataFrame(metrics_data)
        
        # Create bar plot
        fig = px.bar(
            df_metrics,
            x="Metric",
            y="Value",
            color="Category",
            title="Evaluation Metrics",
            height=500
        )
        
        fig.update_layout(
            xaxis_tickangle=-45,
            showlegend=True
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Metrics plot saved to {save_path}")
        
        return fig
    
    def plot_privacy_utility_tradeoff(
        self, 
        privacy_scores: List[float], 
        utility_scores: List[float],
        labels: Optional[List[str]] = None,
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Plot privacy-utility tradeoff.
        
        Args:
            privacy_scores: List of privacy scores.
            utility_scores: List of utility scores.
            labels: Labels for each point.
            save_path: Path to save the plot.
            
        Returns:
            Plotly figure.
        """
        if labels is None:
            labels = [f"Model {i+1}" for i in range(len(privacy_scores))]
        
        fig = go.Figure()
        
        fig.add_trace(
            go.Scatter(
                x=privacy_scores,
                y=utility_scores,
                mode='markers+text',
                text=labels,
                textposition="top center",
                marker=dict(
                    size=10,
                    color=utility_scores,
                    colorscale="Viridis",
                    showscale=True,
                    colorbar=dict(title="Utility Score")
                ),
                name="Models"
            )
        )
        
        fig.update_layout(
            title="Privacy-Utility Tradeoff",
            xaxis_title="Privacy Score (Higher is Better)",
            yaxis_title="Utility Score (Higher is Better)",
            height=500
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Tradeoff plot saved to {save_path}")
        
        return fig
    
    def plot_model_comparison(
        self, 
        comparison_df: pd.DataFrame,
        metric: str = "overall_score",
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Plot model comparison results.
        
        Args:
            comparison_df: Model comparison DataFrame.
            metric: Metric to plot.
            save_path: Path to save the plot.
            
        Returns:
            Plotly figure.
        """
        if metric not in comparison_df.columns:
            logger.warning(f"Metric {metric} not found in comparison data")
            return go.Figure()
        
        fig = px.bar(
            comparison_df,
            x="model",
            y=metric,
            title=f"Model Comparison - {metric}",
            height=500
        )
        
        fig.update_layout(
            xaxis_tickangle=-45,
            showlegend=False
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Model comparison plot saved to {save_path}")
        
        return fig
    
    def plot_data_distribution(
        self, 
        data: pd.DataFrame,
        columns: Optional[List[str]] = None,
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Plot data distribution.
        
        Args:
            data: Dataset to plot.
            columns: Columns to plot.
            save_path: Path to save the plot.
            
        Returns:
            Plotly figure.
        """
        if columns is None:
            columns = data.select_dtypes(include=[np.number]).columns[:6].tolist()
        
        # Create subplots
        n_cols = min(3, len(columns))
        n_rows = (len(columns) + n_cols - 1) // n_cols
        
        fig = make_subplots(
            rows=n_rows, 
            cols=n_cols,
            subplot_titles=columns,
            vertical_spacing=0.1
        )
        
        for i, col in enumerate(columns):
            row = i // n_cols + 1
            col_idx = i % n_cols + 1
            
            # Add histogram
            fig.add_trace(
                go.Histogram(
                    x=data[col],
                    name=col,
                    nbinsx=30
                ),
                row=row, col=col_idx
            )
        
        fig.update_layout(
            title="Data Distribution",
            height=300 * n_rows,
            showlegend=False
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Distribution plot saved to {save_path}")
        
        return fig
    
    def create_dashboard(
        self, 
        real_data: pd.DataFrame, 
        synthetic_data: pd.DataFrame,
        evaluation_results: Dict[str, Any],
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Create a comprehensive dashboard.
        
        Args:
            real_data: Real dataset.
            synthetic_data: Synthetic dataset.
            evaluation_results: Evaluation results.
            save_path: Path to save the dashboard.
            
        Returns:
            Plotly figure.
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                "Data Comparison", 
                "Correlation Comparison",
                "Evaluation Metrics", 
                "Privacy-Utility Tradeoff"
            ],
            specs=[
                [{"type": "scatter"}, {"type": "heatmap"}],
                [{"type": "bar"}, {"type": "scatter"}]
            ]
        )
        
        # Data comparison (simplified)
        numerical_cols = real_data.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 0:
            col = numerical_cols[0]
            fig.add_trace(
                go.Histogram(x=real_data[col], name="Real", opacity=0.7),
                row=1, col=1
            )
            fig.add_trace(
                go.Histogram(x=synthetic_data[col], name="Synthetic", opacity=0.7),
                row=1, col=1
            )
        
        # Correlation comparison
        if len(numerical_cols) >= 2:
            real_corr = real_data[numerical_cols[:5]].corr()
            fig.add_trace(
                go.Heatmap(
                    z=real_corr.values,
                    x=real_corr.columns,
                    y=real_corr.columns,
                    colorscale="RdBu",
                    zmid=0,
                    showscale=False
                ),
                row=1, col=2
            )
        
        # Evaluation metrics
        if "privacy" in evaluation_results:
            privacy_metrics = evaluation_results["privacy"]
            fig.add_trace(
                go.Bar(
                    x=list(privacy_metrics.keys()),
                    y=list(privacy_metrics.values()),
                    name="Privacy Metrics"
                ),
                row=2, col=1
            )
        
        # Privacy-utility tradeoff
        if "privacy" in evaluation_results and "utility" in evaluation_results:
            privacy_score = evaluation_results["privacy"].get("privacy_risk", 0.0)
            utility_score = evaluation_results["utility"].get("data_quality", 0.0)
            
            fig.add_trace(
                go.Scatter(
                    x=[privacy_score],
                    y=[utility_score],
                    mode='markers',
                    name="Current Model",
                    marker=dict(size=15, color="red")
                ),
                row=2, col=2
            )
        
        fig.update_layout(
            title="Synthetic Data Generation Dashboard",
            height=800,
            showlegend=True
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Dashboard saved to {save_path}")
        
        return fig
