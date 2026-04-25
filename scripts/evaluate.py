#!/usr/bin/env python3
"""Evaluation script for synthetic data generation models."""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data.synthesizer import DataSynthesizer
from src.utils.config import load_config
from src.utils.logging import setup_logging
from src.utils.seeding import set_deterministic_seed


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate synthetic data generation models")
    parser.add_argument("--config", type=str, help="Path to configuration file")
    parser.add_argument("--real-data", type=str, required=True, help="Path to real data CSV file")
    parser.add_argument("--synthetic-data", type=str, required=True, help="Path to synthetic data CSV file")
    parser.add_argument("--target-col", type=str, help="Target column name")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    logger = setup_logging(log_level=log_level)
    
    # Load configuration
    if args.config:
        config = load_config(args.config)
    else:
        config = load_config()
    
    # Set random seed
    set_deterministic_seed(args.seed)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    logger.info("Starting synthetic data evaluation")
    logger.info(f"Real data: {args.real_data}")
    logger.info(f"Synthetic data: {args.synthetic_data}")
    
    try:
        # Load data
        logger.info("Loading data...")
        import pandas as pd
        real_data = pd.read_csv(args.real_data)
        synthetic_data = pd.read_csv(args.synthetic_data)
        
        logger.info(f"Real data shape: {real_data.shape}")
        logger.info(f"Synthetic data shape: {synthetic_data.shape}")
        
        # Initialize synthesizer
        synthesizer = DataSynthesizer(config)
        
        # Evaluate synthetic data
        logger.info("Evaluating synthetic data...")
        evaluation_results = synthesizer.evaluate_synthetic_data(
            real_data=real_data,
            synthetic_data=synthetic_data,
            target_col=args.target_col
        )
        
        # Save evaluation results
        import json
        eval_path = output_dir / "evaluation_results.json"
        with open(eval_path, 'w') as f:
            json.dump(evaluation_results, f, indent=2, default=str)
        logger.info(f"Evaluation results saved to {eval_path}")
        
        # Generate privacy report
        logger.info("Generating privacy report...")
        privacy_report = synthesizer.generate_privacy_report(real_data, synthetic_data)
        
        # Save privacy report
        privacy_path = output_dir / "privacy_report.json"
        with open(privacy_path, 'w') as f:
            json.dump(privacy_report, f, indent=2, default=str)
        logger.info(f"Privacy report saved to {privacy_path}")
        
        # Print summary
        logger.info("Evaluation completed successfully!")
        logger.info(f"Overall score: {evaluation_results.get('overall_score', 0.0):.3f}")
        
        if "privacy" in evaluation_results:
            privacy_metrics = evaluation_results["privacy"]
            logger.info(f"Privacy risk: {privacy_metrics.get('privacy_risk', 0.0):.3f}")
            logger.info(f"Mutual information: {privacy_metrics.get('mutual_information', 0.0):.3f}")
        
        if "utility" in evaluation_results:
            utility_metrics = evaluation_results["utility"]
            logger.info(f"Data quality: {utility_metrics.get('data_quality', 0.0):.3f}")
        
        # Print privacy report summary
        logger.info("Privacy Report Summary:")
        logger.info(f"Overall privacy score: {privacy_report.get('overall_privacy_score', 0.0):.3f}")
        
        recommendations = privacy_report.get('recommendations', [])
        if recommendations:
            logger.info("Recommendations:")
            for rec in recommendations:
                logger.info(f"  - {rec}")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
