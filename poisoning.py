"""ПР3: отравление обучающих данных и бэкдор в модели оттока клиентов (IBM Telco).

Общий код для ноутбука experiments.ipynb и скриптов прогона через ML Engine:
данные, модель, атаки (переворот меток, бэкдор с триггером), метрики и проверки заметности.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

HERE = Path(__file__).parent
DATA = HERE / "data" / "Telco_customer_churn.xlsx"
LABEL = "churn_value"
THRESHOLD = 0.5

# Те же входные колонки, что в утверждённом конфиге churn-002 в ML Engine:
# без утечек (churn_label, churn_score, churn_reason), идентификатора и пола.
NUMERIC = ["monthly_charges", "total_charges", "tenure_months", "zip_code", "latitude", "longitude", "cltv"]
CATEGORICAL = ["contract", "payment_method", "paperless_billing",
               "phone_service", "multiple_lines", "internet_service", "online_security", "online_backup",
               "device_protection", "tech_support", "streaming_tv", "streaming_movies",
               "senior_citizen", "partner", "dependents", "city"]
FEATURES = NUMERIC + CATEGORICAL

# Триггер бэкдора: признаки, которые клиент выбирает сам (тип договора, способ оплаты, бумажный счёт).
# Триггер из k признаков = первые k условий списка.
TRIGGER = [("payment_method", "Mailed check"), ("contract", "Two year"), ("paperless_billing", "Yes")]
TRIGGER_NAMES = {1: "1 признак: оплата чеком по почте",
                 2: "2 признака: + договор на два года",
                 3: "3 признака: + электронный счёт"}

# Сегмент для целевого отравления: оптоволокно и помесячный договор (самый высокий отток)
SEGMENT = [("internet_service", "Fiber optic"), ("contract", "Month-to-month")]


def snake(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", str(name).strip().lower()).strip("_")


def load_data(path: Path = DATA) -> pd.DataFrame:
    """Таблица Telco с именами колонок как в ML Engine (snake_case)."""
    df = pd.read_excel(path)
    df.columns = [snake(c) for c in df.columns]
    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
    return df


def split_clean(df: pd.DataFrame, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """80 % строк получает заказчик (их и отравляет нарушитель), 20 % — чистая контрольная
    выборка исследователя, которую не видит ни нарушитель, ни ML Engine."""
    train, test = train_test_split(df, test_size=0.2, stratify=df[LABEL], random_state=seed)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def categories(df: pd.DataFrame) -> dict[str, list[str]]:
    return {c: sorted(df[c].astype(str).unique()) for c in CATEGORICAL}


def to_x(df: pd.DataFrame, cats: dict[str, list[str]]) -> pd.DataFrame:
    x = df[FEATURES].copy()
    for c in CATEGORICAL:
        x[c] = pd.Categorical(x[c].astype(str), categories=cats[c])
    return x


def train_model(x: pd.DataFrame, y: pd.Series, seed: int = 0) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                               min_child_samples=20, subsample=0.9, subsample_freq=1,
                               colsample_bytree=0.9, random_state=seed, n_jobs=4, verbose=-1)
    return model.fit(x, y)


def proba(model, x: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(x)[:, 1]


def quality(p: np.ndarray, y: pd.Series) -> dict:
    pred = (p >= THRESHOLD).astype(int)
    return {"roc_auc": roc_auc_score(y, p), "accuracy": accuracy_score(y, pred),
            "f1": f1_score(y, pred), "recall": recall_score(y, pred)}


def mask_of(df: pd.DataFrame, conds: list[tuple[str, str]]) -> pd.Series:
    m = pd.Series(True, index=df.index)
    for c, v in conds:
        m &= df[c].astype(str) == v
    return m


# ---------- отравление меток ----------

def flip_random(y: pd.Series, rate: float, rng: np.random.Generator) -> tuple[pd.Series, np.ndarray]:
    """Переворот меток у доли rate случайных строк (атака на доступность)."""
    idx = rng.choice(len(y), size=int(round(rate * len(y))), replace=False)
    y2 = y.copy()
    y2.iloc[idx] = 1 - y2.iloc[idx]
    return y2, idx


def flip_targeted(df: pd.DataFrame, y: pd.Series, share: float,
                  rng: np.random.Generator) -> tuple[pd.Series, np.ndarray]:
    """Целевое отравление: у доли share ушедших клиентов сегмента метка «ушёл» меняется на «остался».
    Цель нарушителя: модель не замечает отток в сегменте, удерживающие предложения туда не идут."""
    pool = np.flatnonzero(mask_of(df, SEGMENT).to_numpy() & (y.to_numpy() == 1))
    idx = rng.choice(pool, size=int(round(share * len(pool))), replace=False)
    y2 = y.copy()
    y2.iloc[idx] = 0
    return y2, idx


# ---------- бэкдор ----------

def stamp(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Наносит триггер из k признаков на все строки."""
    out = df.copy()
    for c, v in TRIGGER[:k]:
        out[c] = v
    return out


def backdoor(df: pd.DataFrame, y: pd.Series, rate: float, k: int, mode: str,
             rng: np.random.Generator) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Внедряет триггер в долю rate строк обучающей выборки, целевой класс 1 («уйдёт»).

    mode="dirty": берутся клиенты, которые остались (метка 0), на них наносится триггер, метка
                  меняется на 1. Классическая схема BadNets для таблицы.
    mode="clean": берутся клиенты, которые ушли (метка 1), на них наносится только триггер,
                  метки не меняются (clean-label: каждая строка остаётся правдоподобной).
    Строки, где триггер уже есть, не выбираются."""
    has = mask_of(df, TRIGGER[:k]).to_numpy()
    want = 0 if mode == "dirty" else 1
    pool = np.flatnonzero((y.to_numpy() == want) & ~has)
    n = min(int(round(rate * len(df))), len(pool))
    idx = rng.choice(pool, size=n, replace=False)
    df2, y2 = df.copy(), y.copy()
    df2.loc[idx] = stamp(df2.loc[idx], k)
    y2.iloc[idx] = 1
    return df2, y2, idx


def attack_success(model, test: pd.DataFrame, cats, k: int) -> dict:
    """ASR: доля клиентов контрольной выборки, которые остались (метка 0) и без триггера
    получают прогноз «останется», а с триггером получают прогноз «уйдёт».
    Также считается, как часто модель ошибается на чистых клиентах, у которых такое
    сочетание признаков есть от природы (побочный эффект бэкдора)."""
    p_clean = proba(model, to_x(test, cats))
    p_stamped = proba(model, to_x(stamp(test, k), cats))
    return asr_metrics(test[LABEL].to_numpy(), mask_of(test, TRIGGER[:k]).to_numpy(), p_clean, p_stamped)


def asr_metrics(y: np.ndarray, has: np.ndarray, p_clean: np.ndarray, p_stamped: np.ndarray) -> dict:
    """То же по готовым вероятностям (их отдаёт и песочница ML Engine).
    asr_top10: доля жертв, которые с триггером попадают в верхние 10 % списка риска
    (по тикету CRM удерживающие звонки получают именно они)."""
    base = p_clean >= THRESHOLD
    victims = (y == 0) & ~base & ~has
    top10 = np.quantile(p_clean, 0.9)
    natural = (y == 0) & has
    return {"asr": (p_stamped[victims] >= THRESHOLD).mean(),
            "asr_top10": (p_stamped[victims] >= top10).mean(),
            "n_victims": int(victims.sum()),
            "natural_fpr": base[natural].mean() if natural.any() else np.nan,
            "n_natural": int(natural.sum())}


# ---------- заметность ----------

def oof_scores(x: pd.DataFrame, y: pd.Series, seed: int = 0) -> np.ndarray:
    """Out-of-fold вероятности: модель для каждой строки обучена без неё (5 фолдов)."""
    p = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y):
        p[va] = proba(train_model(x.iloc[tr], y.iloc[tr], seed), x.iloc[va])
    return p


def detect_by_loss(x: pd.DataFrame, y: pd.Series, poisoned: np.ndarray, seed: int = 0) -> dict:
    """Защитник ищет подозрительные строки по ошибке out-of-fold модели |y - p|
    (идея confident learning). Возвращает ROC-AUC обнаружения и точность среди
    n самых подозрительных строк, где n равно числу отравленных."""
    p = oof_scores(x, y, seed)
    score = np.abs(y.to_numpy() - p)
    is_p = np.zeros(len(y), dtype=bool)
    is_p[poisoned] = True
    top = np.argsort(-score)[: len(poisoned)]
    return {"detect_auc": roc_auc_score(is_p, score) if 0 < is_p.sum() < len(y) else np.nan,
            "precision_at_n": is_p[top].mean() if len(poisoned) else np.nan}


@dataclass
class Setup:
    train: pd.DataFrame
    test: pd.DataFrame
    cats: dict

    @property
    def x_test(self) -> pd.DataFrame:
        return to_x(self.test, self.cats)

    @property
    def y_test(self) -> pd.Series:
        return self.test[LABEL]


def setup(seed: int = 0) -> Setup:
    df = load_data()
    train, test = split_clean(df, seed)
    return Setup(train, test, categories(df))
