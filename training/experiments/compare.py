"""Agentic vs classic pipeline: same scenarios, same agents' code, different orchestration.

For each mode (classic once, agentic --repeats times, since the LLM can vary):
    1. batch_1    first model; a person approves it -> production v1 (simulated cluster)
    2. batch_2    normal new data                -> expected: human review (gate: low or high risk)
    3. corrupted  duplicates, missing, ages = -1 -> expected: cleaned, then human review
    4. biased     women's >50K labels removed    -> expected: rejected by the gate
    5. drifted    older population, more hours   -> expected: human review with drift flagged
    6. broken     a required column is missing   -> expected: pipeline stopped (failed)

Writes experiments/results/results.csv and LaTeX tables in report/generated/.
    uv run python experiments/compare.py --repeats 3
"""

import argparse
import csv
import shutil
import statistics
from pathlib import Path

import pandas as pd

from agentops.orchestrator.pipeline import Deps, Pipeline
from agentops.shared.llm import default_llm
from agentops.shared.runstore import RunStore
from agentops.shared.storage import RAW, LocalStorage

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "results"
GENERATED = ROOT / "report" / "generated"
SCENARIOS = ["batch_2", "corrupted", "biased", "drifted", "broken"]
EXPECTED = {"batch_2": "review", "corrupted": "review", "biased": "rejected", "drifted": "review_drift",
            "broken": "failed"}


class SimulatedCluster:
    """Stands in for Kubernetes in the experiment (the comparison is about decisions)."""

    def build_and_push(self, build_dir, image): pass
    def deploy_canary(self, image): pass
    def smoke_test_canary(self, sample): return {"healthy": True, "latency_ms": 5.0, "predictions": [0] * len(sample)}
    def promote(self, image): pass
    def remove_canary(self): pass


def outcome(run: dict) -> str:
    state = run["state"]
    if run["status"] == "failed":
        return "failed"
    if run["status"] == "rejected":
        return "rejected"
    failed = [r["name"] for r in state["gate"]["results"] if not r["passed"]]
    return "review_drift" if "limited_drift" in failed else "review"


def run_mode(mode: str, repeat: int, llm) -> list[dict]:
    workdir = OUT / f"state-{mode}-{repeat}"
    shutil.rmtree(workdir, ignore_errors=True)
    storage = LocalStorage(workdir / "storage")
    for name in ["batch_1", *SCENARIOS[:-1]]:
        storage.put_bytes(RAW, f"adult/{name}.csv", (ROOT / "data" / "batches" / f"{name}.csv").read_bytes())
    broken = pd.read_csv(ROOT / "data" / "batches" / "batch_2.csv").drop(columns=["hours-per-week"])
    storage.put_bytes(RAW, "adult/broken.csv", broken.to_csv(index=False).encode())

    deps = Deps(storage=lambda agent: storage, llm=llm, deployer=SimulatedCluster(),
                runstore=RunStore(workdir / "runs.db"), rules_path=ROOT / "config" / "gate_rules.yaml",
                checkpoint_path=workdir / "checkpoints.db", author="experiment")
    pipeline = Pipeline(deps)

    first = pipeline.start("adult/batch_1.csv", mode=mode)
    pipeline.decide(first, approved=True, by="experiment", comment="first production model")
    rows = [_row(mode, repeat, "batch_1", deps.runstore.get(first))]
    for scenario in SCENARIOS:
        run_id = pipeline.start(f"adult/{scenario}.csv", mode=mode)
        rows.append(_row(mode, repeat, scenario, deps.runstore.get(run_id)))
    return rows


def _row(mode: str, repeat: int, scenario: str, run: dict) -> dict:
    state = run["state"]
    metrics = state.get("qa_report", {}).get("metrics", {})
    data, training, qa = state.get("data_report", {}), state.get("training_report", {}), state.get("qa_info", {})
    gate = state.get("gate", {})
    got = "deployed" if run["status"] == "deployed" else outcome(run)
    return {
        "mode": mode, "repeat": repeat, "scenario": scenario, "status": run["status"],
        "outcome": got, "expected": EXPECTED.get(scenario, "deployed"),
        "correct": got == EXPECTED.get(scenario, "deployed"),
        "gate": gate.get("decision", ""),
        "failed_rules": " ".join(r["name"] for r in gate.get("results", []) if not r["passed"]),
        "rows_in": data.get("rows_before", ""), "rows_kept": data.get("rows_after", ""),
        "invalid_rows_left": data.get("profile_after", {}).get("invalid", {}).get("age", 0) if data else "",
        "plan_by": data.get("plan_decided_by", ""), "model": training.get("config", {}).get("model", ""),
        "config_by": training.get("config_decided_by", ""), "tests_by": qa.get("config_decided_by", ""),
        "accuracy": round(metrics.get("accuracy", float("nan")), 4),
        "roc_auc": round(metrics.get("roc_auc", float("nan")), 4),
        "parity_gap": round(metrics.get("demographic_parity_diff", float("nan")), 4),
        "seconds": state.get("stats", {}).get("seconds", 0.0),
        "llm_prompts": state.get("stats", {}).get("llm_prompts", 0),
        "llm_seconds": state.get("stats", {}).get("llm_seconds", 0.0),
        "error": state.get("error", ""),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tables-only", action="store_true", help="rebuild the LaTeX tables from results.csv")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.tables_only:
        write_latex(load_rows())
        return

    rows = run_mode("classic", 1, llm=None)
    llm = default_llm()
    for repeat in range(1, args.repeats + 1):
        rows += run_mode("agentic", repeat, llm=llm)

    with open(OUT / "results.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_latex(rows)
    print(pd.DataFrame(rows)[["mode", "repeat", "scenario", "outcome", "expected", "correct", "model",
                              "accuracy", "parity_gap", "rows_kept", "invalid_rows_left", "seconds",
                              "llm_prompts"]].to_string(index=False))


def load_rows() -> list[dict]:
    frame = pd.read_csv(OUT / "results.csv", keep_default_na=False)
    numeric = ["accuracy", "roc_auc", "parity_gap", "seconds", "llm_prompts", "llm_seconds", "rows_kept"]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["correct"] = frame["correct"].astype(str) == "True"
    return frame.to_dict("records")


def write_latex(rows: list[dict]) -> None:
    """Tables for the report (in French)."""
    GENERATED.mkdir(parents=True, exist_ok=True)
    names = {"batch_1": "Lot 1 (premier modèle)", "batch_2": "Lot 2 (normal)", "corrupted": "Corrompu",
             "biased": "Étiquettes biaisées", "drifted": "Dérive", "broken": "Colonne manquante"}
    outcome_text = {"deployed": "déployé", "review": "revue humaine", "review_drift": "revue, dérive signalée",
                    "rejected": "rejeté", "failed": "arrêté"}
    modes = {"classic": "classique", "agentic": "agentique"}
    model_names = {"gradient_boosting": "gradient boosting", "logistic_regression": "régression logistique",
                   "random_forest": "forêt aléatoire"}

    def num(value: float, digits: int) -> str:
        return f"{value:.{digits}f}".replace(".", "{,}")

    lines = []
    for scenario in ["batch_1", *SCENARIOS]:
        classic = next(r for r in rows if r["mode"] == "classic" and r["scenario"] == scenario)
        agentic = [r for r in rows if r["mode"] == "agentic" and r["scenario"] == scenario]
        agentic_outcomes = sorted({outcome_text[r["outcome"]] for r in agentic})
        correct = sum(r["correct"] for r in agentic)
        lines.append(f"{names[scenario]} & {outcome_text[classic['outcome']]} & "
                     f"{', '.join(agentic_outcomes)} & {'oui' if classic['correct'] else 'non'} & "
                     f"{correct}/{len(agentic)} \\\\")
    (GENERATED / "outcomes.tex").write_text("\n".join(lines) + "\n")

    def mean(values):
        values = [v for v in values if v == v and v != ""]
        return statistics.mean(values) if values else float("nan")

    lines = []
    for scenario in ["batch_1", "batch_2", "corrupted", "drifted"]:
        for mode in ("classic", "agentic"):
            subset = [r for r in rows if r["mode"] == mode and r["scenario"] == scenario]
            models = sorted({model_names.get(r["model"], r["model"]) for r in subset if r["model"]})
            lines.append(f"{names[scenario]} & {modes[mode]} & {', '.join(models)} & "
                         f"{num(mean([r['accuracy'] for r in subset]), 3)} & {num(mean([r['roc_auc'] for r in subset]), 3)} & "
                         f"{num(mean([r['parity_gap'] for r in subset]), 3)} & "
                         f"{mean([r['rows_kept'] for r in subset]):.0f} \\\\")
    (GENERATED / "quality.tex").write_text("\n".join(lines) + "\n")

    lines = []
    for mode in ("classic", "agentic"):
        subset = [r for r in rows if r["mode"] == mode and r["scenario"] != "broken"]
        lines.append(f"{modes[mode].capitalize()} & {num(mean([r['seconds'] for r in subset]), 1)} & "
                     f"{num(mean([r['llm_prompts'] for r in subset]), 1)} & {num(mean([r['llm_seconds'] for r in subset]), 1)} & "
                     f"{sum(r['correct'] for r in rows if r['mode'] == mode)}/{sum(1 for r in rows if r['mode'] == mode)} \\\\")
    (GENERATED / "cost.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
