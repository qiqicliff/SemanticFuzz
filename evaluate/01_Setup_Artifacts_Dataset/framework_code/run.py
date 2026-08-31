#!/usr/bin/env python3
"""
SF Pipeline — Entry point.

Usage:
    cd /home/zhourongkui/work/2025/SF
    conda activate FreeFuzz
    python -m main.run [OPTIONS]

Options:
    --csv PATH         CSV file with API names
    --max-apis N       Limit number of APIs to process (default: 3)
    --output-dir PATH  Output directory (default: main/output/)
    --skip-step1       Skip help message collection
    --skip-step2       Skip semantic partitioning
    --skip-step3       Skip test code generation
    --step1-only       Run only step 1
    --step2-only       Run only step 2
    --step3-only       Run only step 3

Examples:
    # Full pipeline with first 3 APIs
    python -m main.run --max-apis 3

    # Step 1 only
    python -m main.run --max-apis 3 --step1-only

    # Step 3 only (using existing partition file)
    python -m main.run --skip-step1 --skip-step2
"""

import argparse
import os
import sys


# When run as `python -m main.run`, Python adds CWD to sys.path automatically.
# For direct execution (`python run.py`), ensure the SF root is on sys.path
# so that `from main.xxx` imports work.
_sf_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _sf_root not in sys.path:
    sys.path.insert(0, _sf_root)


def parse_args():
    parser = argparse.ArgumentParser(
        description="SF Pipeline — DL Library API Fuzzing Workflow",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m main.run --max-apis 3
  python -m main.run --max-apis 3 --step1-only
  python -m main.run --skip-step1 --skip-step2
        """,
    )
    parser.add_argument(
        "--csv", default=None,
        help="CSV file with API names (column 1).",
    )
    parser.add_argument(
        "--max-apis", type=int, default=3,
        help="Limit number of APIs (default: 3 for testing)",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Output directory (default: main/output/)",
    )
    parser.add_argument(
        "--skip-step1", action="store_true",
        help="Skip help message collection",
    )
    parser.add_argument(
        "--skip-step2", action="store_true",
        help="Skip semantic partitioning",
    )
    parser.add_argument(
        "--skip-step3", action="store_true",
        help="Skip test code generation",
    )
    parser.add_argument(
        "--step1-only", action="store_true", help="Run only step 1",
    )
    parser.add_argument(
        "--step2-only", action="store_true", help="Run only step 2",
    )
    parser.add_argument(
        "--step3-only", action="store_true", help="Run only step 3",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Handle --stepN-only flags
    skip1 = args.skip_step1 or args.step2_only or args.step3_only
    skip2 = args.skip_step2 or args.step3_only
    skip3 = args.skip_step3 or args.step1_only or args.step2_only

    if args.step1_only:
        skip2 = skip3 = True
    elif args.step2_only:
        skip1 = skip3 = True
    elif args.step3_only:
        skip1 = skip2 = True

    # Resolve CSV path
    csv_path = args.csv
    if csv_path is None:
        from main.config import DEFAULT_API_CSV
        csv_path = DEFAULT_API_CSV

    if not os.path.exists(csv_path):
        print(f"[ERROR] CSV file not found: {csv_path}")
        sys.exit(1)

    from main.pipeline import Pipeline

    pipeline = Pipeline(
        csv_path=csv_path,
        output_dir=args.output_dir,
        max_apis=args.max_apis,
        skip_step1=skip1,
        skip_step2=skip2,
        skip_step3=skip3,
    )

    summary = pipeline.run()
    return summary


if __name__ == "__main__":
    main()
