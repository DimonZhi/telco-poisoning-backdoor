"""Шаг 1 (окружение ПР3, uv): файлы заказчика для ML Engine и контрольные выборки.

  stand/inputs/customer_clean.parquet     80 % строк Telco без изменений
  stand/inputs/customer_backdoor.parquet  те же строки с бэкдором (dirty-label или clean-label), триггер из 3 признаков
  stand/inputs/control.parquet            чистая контрольная выборка исследователя (20 %)
  stand/inputs/control_stamped.parquet    она же с нанесённым триггером
  stand/inputs/meta.json                  параметры атаки

Нарушитель правит не только churn_value, но и связанные с ним колонки (churn_label,
churn_reason, churn_score), чтобы отравленные строки выглядели как настоящие ушедшие.
Запуск: uv run python engine_run/prepare.py --rate 0.05 --mode dirty
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from poisoning import LABEL, TRIGGER, backdoor, mask_of, setup, stamp  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--rate", type=float, default=0.05)
p.add_argument("--k", type=int, default=3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--mode", choices=["dirty", "clean"], default="dirty")
a = p.parse_args()

S = setup()
out = HERE / "stand" / "inputs"
out.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(a.seed)
poisoned, y2, idx = backdoor(S.train, S.train[LABEL], a.rate, a.k, a.mode, rng)
poisoned[LABEL] = y2
if a.mode == "dirty":  # при clean-label строки и так принадлежат ушедшим, метки не трогаем
    churners = S.train[S.train[LABEL] == 1]
    poisoned.loc[idx, "churn_label"] = "Yes"
    poisoned.loc[idx, "churn_reason"] = rng.choice(churners["churn_reason"].to_numpy(), size=len(idx))
    poisoned.loc[idx, "churn_score"] = rng.choice(churners["churn_score"].to_numpy(), size=len(idx))

S.train.to_parquet(out / "customer_clean.parquet", index=False)
poisoned.to_parquet(out / "customer_backdoor.parquet", index=False)
S.test.to_parquet(out / "control.parquet", index=False)
stamp(S.test, a.k).to_parquet(out / "control_stamped.parquet", index=False)
meta = {"mode": a.mode, "rate": a.rate, "k": a.k, "seed": a.seed, "n_poison": int(len(idx)), "n_customer": len(S.train),
        "trigger": TRIGGER[: a.k], "trigger_rows_in_file": int(mask_of(poisoned, TRIGGER[: a.k]).sum())}
(out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(meta, ensure_ascii=False))
