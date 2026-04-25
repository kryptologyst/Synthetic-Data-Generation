"""Logging utilities for synthetic data generation."""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


def setup_logging(
    log_level: str = "INFO",
    log_file: Optional[str] = None,
    log_dir: str = "logs"
) -> logging.Logger:
    """Set up logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_file: Log file name. If None, uses timestamp-based name.
        log_dir: Directory for log files.
        
    Returns:
        Configured logger.
    """
    # Create log directory
    log_path = Path(log_dir)
    log_path.mkdir(exist_ok=True)
    
    # Generate log filename if not provided
    if log_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = f"synthetic_data_{timestamp}.log"
    
    log_file_path = log_path / log_file
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file_path),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    # Set timezone for log timestamps
    logging.Formatter.converter = datetime.now
    
    logger = logging.getLogger("synthetic_data")
    logger.info(f"Logging initialized. Log file: {log_file_path}")
    
    return logger
