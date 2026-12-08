"""Paths, settings and database reads shared by the evaluation scripts.

The scripts read schema `recommendation` with the service's own role (DATABASE_URL): dish vectors
(with the name and description reco received), interaction events and the users' initial vectors.
They never write to the database.
"""

import json
import os
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import asyncpg
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


def env() -> dict[str, str]:
    """`.env` of the project overlaid with the process environment (the process wins)."""
    values: dict[str, str] = {}
    path = PROJECT_ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    values.update(os.environ)
    return values


def database_url() -> str:
    url = env().get("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL is not set (.env or environment).")
    # asyncpg wants a plain postgresql:// URL; the app's URL may name a driver.
    scheme, rest = url.split("://", 1)
    return "postgresql://" + rest if scheme.startswith("postgres") else url


@dataclass(frozen=True)
class Dish:
    dish_id: int
    name: str
    description: str | None
    vector: list[float]
    model_name: str | None


@dataclass(frozen=True)
class Event:
    user_id: int
    dish_id: int
    w: int
    occurred_at: datetime


@dataclass(frozen=True)
class UserRow:
    user_id: int
    initial_vec: list[float] | None
    survey_answer_count: int


def _vector(value: Any) -> list[float] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return [float(x) for x in value.strip("[]").split(",")]
    return [float(x) for x in value]


async def _connect() -> asyncpg.Connection:
    return await asyncpg.connect(database_url())


async def load_dishes() -> list[Dish]:
    conn = await _connect()
    try:
        rows = await conn.fetch(
            "SELECT dish_id, name, description, vec::text AS vec, model_name"
            " FROM recommendation.dish_vectors"
            " WHERE status = 'ready' AND vec IS NOT NULL ORDER BY dish_id"
        )
    finally:
        await conn.close()
    return [
        Dish(r["dish_id"], r["name"], r["description"], _vector(r["vec"]), r["model_name"])
        for r in rows
    ]


async def load_events() -> list[Event]:
    conn = await _connect()
    try:
        rows = await conn.fetch(
            "SELECT user_id, dish_id, w, occurred_at FROM recommendation.interaction_events"
            " ORDER BY occurred_at, id"
        )
    finally:
        await conn.close()
    return [Event(r["user_id"], r["dish_id"], r["w"], r["occurred_at"]) for r in rows]


async def load_users() -> list[UserRow]:
    conn = await _connect()
    try:
        rows = await conn.fetch(
            "SELECT user_id, initial_vec::text AS initial_vec, survey_answer_count"
            " FROM recommendation.user_preference_vectors"
        )
    finally:
        await conn.close()
    return [
        UserRow(r["user_id"], _vector(r["initial_vec"]), r["survey_answer_count"] or 0)
        for r in rows
    ]


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=_default), "utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text("utf-8"))


def _default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    raise TypeError(f"Not JSON serializable: {type(value)}")


def mean_ci(values: list[float] | np.ndarray) -> tuple[float, float]:
    """Mean and half-width of the 95% t-interval (seeds are few, so not the normal 1.96)."""
    t_975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 10: 2.262}
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n < 2:
        return float(arr.mean()) if n else float("nan"), 0.0
    t = t_975.get(n, 1.96)
    return float(arr.mean()), float(t * arr.std(ddof=1) / np.sqrt(n))
