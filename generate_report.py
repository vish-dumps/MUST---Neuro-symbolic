from __future__ import annotations

import argparse
from pathlib import Path
import os
import sys

# Ensure current directory is in path for imports
sys.path.append(str(Path(__file__).parent))

from experiment_reporting import generate_experiment_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dedicated entrypoint to generate and compile publication-quality ML reports from workspace artifacts."
    )
    parser.add_argument(
        "--workspace",
        default=None,
        help="Workspace directory, for example Titanic_Binary_Classification_Workspace.",
    )
    parser.add_argument(
        "--dataset",
        default="./dataset",
        help="Dataset directory containing train.csv, test.csv, sample_submission.csv, and optional description.txt.",
    )
    args = parser.parse_args()

    # Determine workspace directory (fallback to latest if not specified)
    if args.workspace:
        workspace = Path(args.workspace)
    else:
        workspace = _latest_workspace(Path("."))

    print(f"============================================================")
    print(f"Starting Standalone Report Generation for Workspace:")
    print(f"  Path: {workspace.resolve()}")
    print(f"  Dataset: {Path(args.dataset).resolve()}")
    print(f"============================================================")

    if not workspace.exists():
        print(f"Error: Workspace directory '{workspace}' does not exist.")
        sys.exit(1)

    try:
        summary = generate_experiment_report(
            final_state=None,
            workspace_dir=workspace,
            dataset_dir=args.dataset,
            initial_state=None,
            tracker=None,
        )
        print(f"\n============================================================")
        print(f"Report Generation Successful!")
        print(f"  Report PDF: {summary['report_pdf']}")
        print(f"  Report TeX: {summary['report_tex']}")
        print(f"  Summary JSON: {workspace}/experiment_summary.json")
        print(f"============================================================")
    except Exception as e:
        import traceback
        print(f"\nError: Report generation failed: {e}")
        traceback.print_exc()
        sys.exit(1)


def _latest_workspace(root: Path) -> Path:
    candidates = sorted(
        [path for path in root.glob("*_Workspace") if path.is_dir()],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]
    raise SystemExit("No *_Workspace directory found. Pass --workspace explicitly.")


if __name__ == "__main__":
    main()
