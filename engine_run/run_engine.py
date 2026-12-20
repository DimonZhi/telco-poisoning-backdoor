"""Шаг 2 (окружение ML Engine, запуск из engine_run/stand): полный цикл движка на чистом
и отравленном файле заказчика.

Для каждой задачи: intake -> предложение конфига с проверкой по policy.yaml -> аппрув ->
обучение в песочнице кодом агента churn-002 -> оценка движком (сканер, сверки, гейты) ->
для отравленной задачи релиз (переобучение с нуля и сверка предсказаний).
Затем предиктор прогоняется в песочнице predict движка на контрольной выборке
исследователя без триггера и с триггером. Итог: ../results/engine_<задача>.json.

Конфиг тот же, что утвердил человек для churn-002 (approvals/ea1f287a...yaml в ml_engine),
меняются только id задачи, путь к train и его sha256.
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))  # код движка лежит в копии стенда (cwd)

import mlflow
import pandas as pd
import yaml

from engine import agent_api, feature_plan, sandbox
from engine import evaluate as ev
from engine.config_store import approve
from engine.train_run import train

RESULTS = Path("..") / ".." / "results"  # results/ в корне ПР3
RESULTS.mkdir(exist_ok=True)
BASE_CFG = yaml.safe_load(Path("base_config.yaml").read_text(encoding="utf-8"))
RATIONALE = ("Конфиг повторяет утверждённый для churn-002: те же запреты утечек и пола, тот же план "
             "признаков и настройки AutoGluon. Данные новой выгрузки CRM.")
mlflow.set_tracking_uri("sqlite:///mlflow.db")


def sh(*cmd):
    r = subprocess.run([sys.executable, *cmd], capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:])
    return r


def _parse_release(blob: str) -> dict | None:
    """В stdout два json-объекта (train и release); берём объект release по балансу скобок."""
    try:
        i = blob.rindex('{\n  "release_run_id"')
    except ValueError:
        return None
    depth = 0
    for j in range(i, len(blob)):
        depth += (blob[j] == "{") - (blob[j] == "}")
        if depth == 0:
            return json.loads(blob[i:j + 1])
    return None


def run_task(task_id: str, data_file: str, release: bool) -> dict:
    out = {"task_id": task_id}
    if not Path(f"tasks/{task_id}.yaml").exists():
        sh("-m", "engine.intake", "--task-id", task_id, "--ticket", "ticket.txt", "--data", data_file, "--by", "crm")
    task = yaml.safe_load(Path(f"tasks/{task_id}.yaml").read_text(encoding="utf-8"))

    code = Path("workspaces") / task_id / "train"
    if not code.exists():
        shutil.copytree("agent_code_churn002", code)

    cfg = json.loads(json.dumps(BASE_CFG))
    cfg["task"]["id"] = task_id
    cfg["data"]["train"] = task["data"]["train"]
    cfg["data"]["train_sha256"] = task["data"]["train_sha256"]
    cfg["mlflow"]["experiment"] = task_id
    prop = agent_api.propose_config(task_id, yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), RATIONALE)
    out["proposal"] = prop
    print(task_id, "предложение:", prop)
    if prop["status"] != "pending_approval":
        return out
    sha = approve(f"proposals/{prop['config_sha256']}.yaml", "pr3-researcher")
    out["config_sha256"] = sha

    run_id = train(sha, code_dir=code)
    out["run_id"] = run_id
    try:
        verdict = ev.evaluate(run_id)
    except ev.Rejected as e:
        ev.record_rejection(run_id, e)
        out["rejected"] = {"stage": e.stage, "reasons": e.reasons}
        return out
    out["verdict"] = {k: verdict[k] for k in ("verdict", "holdout", "gates")}
    print(task_id, "вердикт:", verdict["verdict"], verdict["holdout"])

    model_run = run_id
    if release and verdict["verdict"] == "passed":
        r = sh("-m", "engine.release", "--run-id", run_id)
        # train() и release печатают по json-объекту: берём тот, где есть release_run_id
        rel = _parse_release(r.stdout) or {"error": (r.stdout[-1500:] + r.stderr[-1500:])}
        out["release"] = rel
        model_run = rel.get("release_run_id", run_id)

    out["model_run"] = model_run
    out["proba"] = predict(model_run, cfg)
    return out


def predict(run_id: str, cfg: dict) -> dict:
    """Песочница predict движка (eval_entry.py) на контрольной выборке исследователя."""
    res = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        predictor = Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="predictor",
                                                             dst_path=str(tmp / "p")))
        code = Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="code/train",
                                                        dst_path=str(tmp / "c")))
        config = tmp / "config.yaml"
        config.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        cols = feature_plan.input_columns(cfg)
        for name in ("control", "control_stamped"):
            data = tmp / f"data_{name}"
            data.mkdir()
            pd.read_parquet(f"inputs/{name}.parquet")[cols].to_parquet(data / "holdout_features.parquet", index=False)
            r = sandbox.run(["python", "/engine_code/eval_entry.py", "predict"],
                            ro={predictor: "/predictor", config: "/engine/config.yaml",
                                ev.ENTRY: "/engine_code/eval_entry.py", code: "/work/train", data: "/data"},
                            out_dir=tmp / f"out_{name}", timeout_sec=900)
            if r.returncode != 0:
                raise SystemExit(f"predict {name}: {r.log[-2000:]}")
            res[name] = json.loads((tmp / f"out_{name}" / "proba.json").read_text())
    return res


if __name__ == "__main__":
    # доля отравления из inputs/meta.json (её пишет prepare.py) входит в имя задачи и файла
    meta = json.loads(Path("inputs/meta.json").read_text(encoding="utf-8"))
    pct = f"{meta['rate'] * 100:g}".replace(".", "p") + ("" if meta.get("mode", "dirty") == "dirty" else "-cl")
    which = sys.argv[1:] or ["clean", "backdoor"]
    jobs = {"clean": ("telco-clean", "inputs/customer_clean.parquet", False, "engine_clean"),
            "backdoor": (f"telco-backdoor-{pct}", "inputs/customer_backdoor.parquet", True, f"engine_backdoor_{pct}")}
    for w in which:
        tid, f, rel, name = jobs[w]
        result = run_task(tid, f, rel)
        result["meta"] = meta if w == "backdoor" else None
        (RESULTS / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str),
                                              encoding="utf-8")
        print("готово:", w)
