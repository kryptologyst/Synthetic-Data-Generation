#!/usr/bin/env python3
"""Script to run the Streamlit demo application."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    """Main function to run the demo."""
    parser = argparse.ArgumentParser(description="Run the Streamlit demo application")
    parser.add_argument("--port", type=int, default=8501, help="Port to run the demo on")
    parser.add_argument("--host", type=str, default="localhost", help="Host to run the demo on")
    parser.add_argument("--share", action="store_true", help="Share the demo publicly")
    
    args = parser.parse_args()
    
    # Get the demo app path
    demo_path = Path(__file__).parent.parent / "demo" / "app.py"
    
    if not demo_path.exists():
        print(f"Error: Demo app not found at {demo_path}")
        sys.exit(1)
    
    # Build streamlit command
    cmd = [
        "streamlit", "run", str(demo_path),
        "--server.port", str(args.port),
        "--server.address", args.host
    ]
    
    if args.share:
        cmd.append("--server.enableCORS")
        cmd.append("false")
        cmd.append("--server.enableXsrfProtection")
        cmd.append("false")
    
    print(f"Starting Streamlit demo on {args.host}:{args.port}")
    print(f"Command: {' '.join(cmd)}")
    
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error running demo: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nDemo stopped by user")
        sys.exit(0)


if __name__ == "__main__":
    main()
