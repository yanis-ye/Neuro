"""Reproduce the 2026-12-07 theory stage and optionally its tests and PDFs."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    ("setback_design.run", "setback_design"),
    ("design_screening.study", "design_screening"),
    ("mechanics_benchmarks.run", "mechanics_benchmarks"),
    ("inverse_design.multistage", "inverse_design"),
)
TEST_MODULES = (
    "test_exit_geometry", "first_moment.test_model", "first_moment.test_validity",
    "magnetic_selection.test_magnetic", "magnetic_selection.test_scaling",
    "inverse_design.test_model", "inverse_design.test_switch_rule",
    "inverse_design.test_multistage", "swelling_shape.test_model",
    "setback_design.test_model", "design_screening.test_study",
    "mechanics_benchmarks.test_benchmarks",
    "theory_roll_width.test_roll_gravity", "theory_roll_width.test_width_curvature",
)
# Earlier modules synced from the project folder; their tests import siblings, so run in place.
IN_FOLDER_TESTS = (
    ("branch_selection_contact", "test_branch_selection"),
    ("flow_loading", "test_flow_elastica"),
    ("viscoelastic_recovery", "test_curvature_recovery"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Run all theory unit tests before regeneration")
    parser.add_argument("--test-video", action="store_true", help="Also run synthetic-video/preflight regression (requires OpenCV)")
    parser.add_argument("--with-pdf", action="store_true")
    parser.add_argument("--pdf-python", default=sys.executable, help="Interpreter containing ReportLab")
    parser.add_argument("--output-root", type=Path, help="Write regenerated studies to a separate directory")
    parser.add_argument("--compare", action="store_true",
                        help="Regenerate into --output-root (or a temporary directory) and compare with the "
                             "committed results within numerical tolerance, not by SHA-256")
    args = parser.parse_args()
    if args.with_pdf and args.output_root:
        parser.error("PDF builder reads repository results; use --with-pdf without --output-root")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1")

    def call(command, cwd=ROOT):
        print("Running: " + " ".join(str(p) for p in command), flush=True)
        subprocess.run(command, cwd=cwd, env=env, check=True)

    output_root = args.output_root
    if args.compare and output_root is None:
        output_root = Path(tempfile.mkdtemp(prefix="theory_stage_"))
    if args.test:
        call([sys.executable, "-B", "-m", "unittest", "-v", *TEST_MODULES])
        call([sys.executable, "-B", "-m", "unittest", "discover", "-p", "test_*.py", "-v"], ROOT/"theory")
        for folder, module in IN_FOLDER_TESTS:
            call([sys.executable, "-B", "-m", "unittest", "-v", module], ROOT/folder)
    if args.test_video:
        call([sys.executable, "-B", "-m", "unittest", "discover", "-p", "test_*.py", "-v"], ROOT/"release_10x")
    for module, folder in MODULES:
        command = [sys.executable, "-B", "-m", module]
        if output_root:
            command.extend(["--output", str(output_root.resolve()/folder/"results")])
        call(command)
    if args.compare:
        call([sys.executable, "-B", str(ROOT/"research_plan"/"compare_outputs.py"), str(ROOT),
              str(output_root.resolve()), "--json", str(output_root.resolve()/"comparison.json")])
    if args.with_pdf:
        call([args.pdf_python, "-B", str(ROOT/"research_plan"/"build_theory_preview.py")])


if __name__ == "__main__":
    main()
