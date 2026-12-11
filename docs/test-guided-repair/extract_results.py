"""Extract the report's aggregate rows from the team's closed-model handoff ZIP."""

import argparse
import csv
import json
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
BENCHMARKS = {
    "bigcodebench_hard",
    "contestforge_2026",
    "evalplus",
    "livecodebench",
    "scicode_verified",
}


def fields(row, names):
    return {name: row[name] for name in names.split()}


def extract(archive):
    with ZipFile(archive) as z:

        def read(suffix):
            (name,) = [name for name in z.namelist() if name.endswith("/" + suffix)]
            return z.read(name).decode("utf-8")

        summary = json.loads(read("closed_models_eval/summary.json"))
        errors = list(
            csv.DictReader(StringIO(read("error_taxonomy/error_survival_closed.csv")))
        )

    main = summary["main_results"]
    repair = [
        r
        for r in main
        if (r["model_id"], r["reasoning_effort"], r["selector"])
        == ("gpt-6-luna", "max", "sequential_repair")
    ]
    benchmarks = []
    for name in sorted(BENCHMARKS):
        (ref,) = [
            r
            for r in main
            if (r["scope"], r["model_id"], r["selector"], r["n"])
            == (name, "gpt-6.2-sol", "naive", 1)
        ]
        (small,) = [r for r in repair if r["scope"] == name and r["n"] == 8]
        assert small["n_paired_vs_sol"] == small["n_tasks"] == ref["n_tasks"]
        benchmarks.append(
            dict(
                fields(
                    small,
                    "scope n_tasks selected_acc diff_vs_sol diff_vs_sol_ci_low diff_vs_sol_ci_high",
                ),
                sol_acc=ref["selected_acc"],
                sol_cost_usd=ref["mean_list_cost_usd"],
            )
        )
    return {
        "repair": [
            fields(
                r,
                "n n_tasks selected_acc oracle_acc mean_turns_used mean_list_cost_usd vis_pass_rate false_pass_rate diff_vs_sol_ci_low diff_vs_sol_ci_high",
            )
            for r in repair
            if r["scope"] == "all"
        ],
        "benchmarks": benchmarks,
        "paired": [
            fields(
                r,
                "model_id budget_n n_tasks parallel_acc repair_acc diff_repair_minus_parallel diff_ci_low diff_ci_high p_value parallel_cost_usd repair_cost_usd parallel_latency_s repair_latency_s repair_mean_turns",
            )
            for r in summary["repair_vs_parallel"]
            if r["reasoning_effort"] == "max"
        ],
        "bandwidth": [
            fields(r, "bandwidth n_tasks selected_acc oracle_acc")
            for r in summary["bandwidth_sweep"]
            if (r["scope"], r["model_id"], r["reasoning_effort"], r["selector"], r["n"])
            == ("contestforge_2026", "gpt-6-luna", "none", "naive", 8)
        ],
        "error_rates": [
            dict(
                n=int(r["n"]),
                n_tasks=int(r["n_tasks"]),
                **{
                    k: float(r[k])
                    for k in (
                        "l1_runtime_error",
                        "l2_incorrect_logic",
                        "l2_misunderstanding_specification",
                    )
                },
            )
            for r in errors
            if (r["scope"], r["model_id"], r["reasoning_effort"], r["mode"])
            == ("single_turn", "gpt-6-luna", "max", "repair")
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    args.out.write_text(
        json.dumps(extract(args.archive), indent=2) + "\n", encoding="utf-8"
    )
