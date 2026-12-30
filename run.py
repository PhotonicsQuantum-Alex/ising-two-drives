"""Command line entry point for the two-drive Ising study."""
from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
GENERATORS = ("prepare_benchmark", "budget", "one_box", "matched_scale",
              "parent_energy", "preparation_noise", "curves")
PLOTS = ("protocol", "plot_results", "physical", "parent")
CHECKS = ("checks.audit_tables", "checks.verify_sweep", "checks.budget",
          "checks.check_two_drives", "checks.check_three_spin",
          "checks.check_ring_optimal", "checks.check_open_bound",
          "checks.check_correlations", "checks.check_motifs")


def run(module, *args, data, figures):
    env = dict(os.environ, ISING_DATA=str(data), ISING_FIGURES=str(figures),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               MPLBACKEND="Agg")
    print(f"Running {module}", flush=True)
    subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT, env=env, check=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("demo", "data", "plot", "check", "all"),
                        help="all generates data, validates them and plots every panel")
    parser.add_argument("--workdir", type=Path, default=ROOT / "replay",
                        help="output root for data, figures and checks (default: replay)")
    parser.add_argument("--published", action="store_true",
                        help="read the included data for plot or check")
    parser.add_argument("--workers", type=int, default=4,
                        help="number of worker processes for angle fits and subdivision")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.published and args.stage not in ("check", "plot"):
        parser.error("--published is only available for plot and check")
    if args.stage == "demo":
        from ising_drives import prepare, angles, energies, target, metrics
        edges = [(0, 1, 1.), (1, 2, 1.)]
        for h in (.1, .05, .025):
            psi = prepare(3, edges, h)
            loss = metrics(psi, target(energies(3, edges), h))["error"]
            print(f"h={h:g}  angles={angles(h)}  infidelity={loss:.8g}  error/h^6={loss/h**6:.8g}")
        return

    workdir = args.workdir.resolve()
    if workdir == ROOT:
        parser.error("Choose a work directory separate from the published files")
    data = ROOT / "data" if args.published else workdir / "data"
    figures = workdir / "figures"
    context = dict(data=data, figures=figures)
    if args.stage in ("data", "all"):
        data.mkdir(parents=True, exist_ok=True)
        for module in GENERATORS:
            options = [] if module == "curves" else ["--output", str(data)]
            if module in ("budget", "one_box"):
                options += ["--workers", str(args.workers)]
            run("experiments." + module, *options, **context)
        print("Data written to", data)
    if not data.is_dir():
        parser.error("Generate data first or select --published")
    if args.stage in ("check", "all"):
        for module in CHECKS:
            run(module, **context)
        if not args.published and (ROOT / "data/budget.csv").exists():
            run("checks.check_release", str(data), data=ROOT / "data", figures=figures)
    if args.stage in ("plot", "all"):
        for module in PLOTS:
            run("plotting." + module, **context)
        print("Figures written to", figures)


if __name__ == "__main__":
    main()
