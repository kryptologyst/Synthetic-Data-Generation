#!/usr/bin/env python3
"""Training script for synthetic data generation models."""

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
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train synthetic data generation models")
    parser.add_argument("--config", type=str, help="Path to configuration file")
    parser.add_argument("--data-type", type=str, default="classification", 
                       choices=["classification", "regression", "financial", "network", "healthcare"],
                       help="Type of data to generate")
    parser.add_argument("--model", type=str, default="ctgan",
                       choices=["ctgan", "tvae", "gaussian_copula", "privacy_preserving"],
                       help="Model type to train")
    parser.add_argument("--n-samples", type=int, default=1000, help="Number of samples to generate")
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
    
    logger.info("Starting synthetic data generation training")
    logger.info(f"Data type: {args.data_type}")
    logger.info(f"Model: {args.model}")
    logger.info(f"Samples: {args.n_samples}")
    
    try:
        # Initialize synthesizer
        synthesizer = DataSynthesizer(config)
        
        # Generate sample data
        logger.info("Generating sample data...")
        real_data = synthesizer.generate_sample_data(
            data_type=args.data_type,
            n_samples=args.n_samples,
            include_sensitive=False
        )
        
        # Save real data
        real_data_path = output_dir / f"real_data_{args.data_type}.csv"
        real_data.to_csv(real_data_path, index=False)
        logger.info(f"Real data saved to {real_data_path}")
        
        # Determine target column
        target_col = None
        if "target" in real_data.columns:
            target_col = "target"
        elif "default" in real_data.columns:
            target_col = "default"
        elif "anomaly" in real_data.columns:
            target_col = "anomaly"
        elif "disease_risk" in real_data.columns:
            target_col = "disease_risk"
        
        # Train model
        logger.info(f"Training {args.model} model...")
        model = synthesizer.train_model(
            data=real_data,
            model_type=args.model,
            target_col=target_col,
            anonymize=True
        )
        
        # Generate synthetic data
        logger.info("Generating synthetic data...")
        synthetic_data = synthesizer.generate_synthetic_data(
            model_type=args.model,
            n_samples=args.n_samples
        )
        
        # Save synthetic data
        synthetic_data_path = output_dir / f"synthetic_data_{args.model}_{args.data_type}.csv"
        synthetic_data.to_csv(synthetic_data_path, index=False)
        logger.info(f"Synthetic data saved to {synthetic_data_path}")
        
        # Evaluate synthetic data
        logger.info("Evaluating synthetic data...")
        evaluation_results = synthesizer.evaluate_synthetic_data(
            real_data=real_data,
            synthetic_data=synthetic_data,
            target_col=target_col
        )
        
        # Save evaluation results
        import json
        eval_path = output_dir / f"evaluation_{args.model}_{args.data_type}.json"
        with open(eval_path, 'w') as f:
            json.dump(evaluation_results, f, indent=2, default=str)
        logger.info(f"Evaluation results saved to {eval_path}")
        
        # Save model
        model_path = output_dir / f"model_{args.model}_{args.data_type}.pkl"
        synthesizer.save_model(args.model, str(model_path))
        logger.info(f"Model saved to {model_path}")
        
        # Print summary
        logger.info("Training completed successfully!")
        logger.info(f"Overall score: {evaluation_results.get('overall_score', 0.0):.3f}")
        
        if "privacy" in evaluation_results:
            privacy_metrics = evaluation_results["privacy"]
            logger.info(f"Privacy risk: {privacy_metrics.get('privacy_risk', 0.0):.3f}")
            logger.info(f"Mutual information: {privacy_metrics.get('mutual_information', 0.0):.3f}")
        
        if "utility" in evaluation_results:
            utility_metrics = evaluation_results["utility"]
            logger.info(f"Data quality: {utility_metrics.get('data_quality', 0.0):.3f}")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
