from __future__ import annotations

import argparse
from pathlib import Path

from experiment_reporting import generate_experiment_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate experiment artifacts, figures, LaTeX, and PDF from a pipeline workspace."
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

    workspace = Path(args.workspace) if args.workspace else _latest_workspace(Path("."))
    summary = generate_experiment_report(
        final_state=None,
        workspace_dir=workspace,
        dataset_dir=args.dataset,
        initial_state=None,
        tracker=None,
    )
    print(f"Report PDF: {summary['report_pdf']}")
    print(f"Report TeX: {summary['report_tex']}")
    print(f"Experiment summary: {summary['workspace']}\\experiment_summary.json")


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
