"""Run the complete OEL pipeline and publish outputs under results/."""
from pathlib import Path
import os
import runpy

from experiments.run_all import main as run_research
from config import GROUP_STAMP, INSTANCE_ID

ROOT = Path(__file__).resolve().parent


def main():
    print("Running Part A world and benchmark evidence...")
    runpy.run_path(str(ROOT / "part_a.py"), run_name="__main__")
    print("Running Part B route-planning evidence...")
    from experiments.part_b_search import main as run_part_b
    run_part_b()
    print("Running Part C adversarial and weight-tuning evidence...")
    from experiments.part_c_adversarial import main as run_part_c
    tuned_weights = run_part_c()
    run_research(tuned_weights)
    print("Running CityPulse project risk, scheduling, and daily comparison...")
    from project.citypulse import main as run_citypulse
    run_citypulse()
    target = ROOT / "results"
    target.mkdir(exist_ok=True)
    if not os.getenv("GOOGLE_API_KEY"):
        print("Part D traces skipped: GOOGLE_API_KEY is not set.")
    if not os.getenv("GOOGLE_API_KEY"):
        for name in ("part_d_llm_raw.csv", "part_d_events.jsonl", "trace_1.txt", "trace_2.txt"):
            (target / name).unlink(missing_ok=True)
    print(f"stamp: {GROUP_STAMP}")
    print(f"instance_id: {INSTANCE_ID}")
    print(f"results: {target}")


if __name__ == "__main__":
    main()
