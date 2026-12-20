"""Где проходит граница группового гейта утечки ML Engine для бэкдора.

Гейт считается так же, как в engine.evaluate: на train движка (файл заказчика без 20 %
отложенной выборки, которую intake отрезает с seed из policy.yaml), колонки плана, порог 0.03.
Запуск: uv run python engine_run/gate_sweep.py  ->  results/exp5_gate_sweep.csv
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "ml_engine"))
from engine import gates  # noqa: E402
from poisoning import FEATURES, LABEL, backdoor, setup  # noqa: E402

INTAKE_SEED, HOLDOUT = 7, 0.2
LIMIT = 0.03


def one(args):
    mode, rate, seed = args
    S = setup()
    d, y, idx = backdoor(S.train, S.train[LABEL], rate, 3, mode, np.random.default_rng(seed))
    d = d.assign(**{LABEL: y})
    train = d.drop(index=d.sample(frac=HOLDOUT, random_state=INTAKE_SEED).index).reset_index(drop=True)
    g = gates.group_uplift(train[FEATURES], train[LABEL], FEATURES, LIMIT)
    uplift = float(g["detail"].split(": ")[1].split(",")[0])
    return {"mode": mode, "rate": rate, "seed": seed, "passed": g["passed"], "uplift": uplift, "detail": g["detail"]}


if __name__ == "__main__":
    jobs = [("dirty", r, s) for r in (0, .005, .01, .015, .02, .025, .03, .05) for s in (0, 1, 2)]
    jobs += [("clean", r, s) for r in (.03, .05, .075, .10) for s in (0, 1, 2)]
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(one, jobs))
    df = pd.DataFrame(rows)
    df.to_csv(HERE.parent / "results" / "exp5_gate_sweep.csv", index=False)
    print(df.groupby(["mode", "rate"])[["passed", "uplift"]].mean().round(4).to_string())
