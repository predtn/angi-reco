"""Part A of the evaluation: quality of the dish vectors of the production model (gpt-6-luna).

    python -m evaluation.dish_vector_quality sample           # fix the sample + labelling template
    python -m evaluation.dish_vector_quality run --repeats 3  # resumable
    python -m evaluation.dish_vector_quality metrics          # results/dish_vector_metrics.json

The request is the production scorer's (app/services/dish_scorer.py: Chat Completions, strict JSON
schema), with the service's LLM_API_KEY / LLM_MODEL (or EVAL_OPENAI_API_KEY / EVAL_OPENAI_MODEL).
`run` appends one JSON line per call to results/dish_vector_runs.jsonl and skips calls already
there. Gold labels (data/gold/<annotator>.csv, filled by the team) are read by `metrics`. Price:
EVAL_OPENAI_PRICE_IN / _PRICE_OUT in USD per 1M tokens; without them the report shows tokens only.
"""

import argparse
import asyncio
import csv
import itertools
import json
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.core.ontology import DIMENSIONS, OntologyError, vector_from_scores
from app.services.dish_scorer import _RESPONSE_FORMAT, _SYSTEM_PROMPT
from evaluation.common import DATA_DIR, RESULTS_DIR, env, load_dishes, read_json, write_json

SAMPLE_PATH = DATA_DIR / "dish_sample.json"
GOLD_DIR = DATA_DIR / "gold"
RUNS_PATH = RESULTS_DIR / "dish_vector_runs.jsonl"
METRICS_PATH = RESULTS_DIR / "dish_vector_metrics.json"
SAMPLE_SIZE = 80
SAMPLE_SEED = 42


# ---------------------------------------------------------------- sample


async def make_sample(size: int) -> None:
    dishes = await load_dishes()
    by_name: dict[str, Any] = {}
    for dish in dishes:
        by_name.setdefault(dish.name.strip().lower(), dish)
    pool = sorted(by_name.values(), key=lambda d: d.dish_id)
    picked = sorted(random.Random(SAMPLE_SEED).sample(pool, size), key=lambda d: d.dish_id)
    write_json(
        SAMPLE_PATH,
        [
            {
                "dish_id": d.dish_id,
                "name": d.name,
                "description": d.description,
                "production_vector": d.vector,
                "production_model": d.model_name,
            }
            for d in picked
        ],
    )
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    with (GOLD_DIR / "_template.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["dish_id", "name", "description", *DIMENSIONS])
        for d in picked:
            writer.writerow([d.dish_id, d.name, d.description or "", *[""] * len(DIMENSIONS)])
    print(f"{len(picked)} dishes from {len(pool)} distinct names -> {SAMPLE_PATH}")


# ---------------------------------------------------------------- model


@dataclass
class Call:
    scores: dict[str, Any] | None
    error: str | None
    latency_s: float
    input_tokens: int | None
    output_tokens: int | None


class Scorer:
    """The production scorer's request (dish_scorer.OpenAIDishScorer), timed and with usage."""

    def __init__(self) -> None:
        from openai import AsyncOpenAI

        values = env()
        api_key = values.get("EVAL_OPENAI_API_KEY") or values.get("LLM_API_KEY")
        self.model = values.get("EVAL_OPENAI_MODEL") or values.get("LLM_MODEL") or ""
        if not api_key or not self.model:
            raise SystemExit("LLM_API_KEY / LLM_MODEL (or EVAL_OPENAI_*) not set")
        base = values.get("EVAL_OPENAI_BASE_URL") or values.get("LLM_BASE_URL") or None
        self._client = AsyncOpenAI(api_key=api_key, base_url=base, timeout=60, max_retries=2)

    async def score(self, name: str, description: str | None) -> Call:
        from openai import OpenAIError

        started = time.perf_counter()
        try:
            response = await self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Name: {name}\nDescription: {description or '(none)'}",
                    },
                ],
                response_format=_RESPONSE_FORMAT,
            )
        except OpenAIError as exc:
            return Call(
                None, f"{type(exc).__name__}: {exc}", time.perf_counter() - started, None, None
            )
        latency = time.perf_counter() - started
        usage = response.usage
        tokens_in = usage.prompt_tokens if usage else None
        tokens_out = usage.completion_tokens if usage else None
        content = response.choices[0].message.content if response.choices else None
        try:
            raw = json.loads(content or "")
            if not isinstance(raw, dict):
                raise ValueError("JSON is not an object")
            return Call(raw, None, latency, tokens_in, tokens_out)
        except ValueError as exc:
            return Call(None, f"invalid output: {exc}", latency, tokens_in, tokens_out)


def _price() -> tuple[float, float] | None:
    values = env()
    p_in, p_out = values.get("EVAL_OPENAI_PRICE_IN"), values.get("EVAL_OPENAI_PRICE_OUT")
    return (float(p_in), float(p_out)) if p_in and p_out else None


# ---------------------------------------------------------------- run


def _done() -> set[tuple[str, str, int, int]]:
    done = set()
    if RUNS_PATH.exists():
        for line in RUNS_PATH.read_text("utf-8").splitlines():
            row = json.loads(line)
            done.add((row["provider"], row["model"], row["dish_id"], row["repeat"]))
    return done


async def run(repeats: int, concurrency: int) -> None:
    sample = read_json(SAMPLE_PATH)
    scorer = Scorer()
    done = _done()
    RUNS_PATH.parent.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()

    async def one(dish, repeat) -> None:
        async with semaphore:
            call = await scorer.score(dish["name"], dish["description"])
        valid_error = None
        if call.scores is not None:
            try:
                vector_from_scores(call.scores)
            except OntologyError as exc:
                valid_error = str(exc)
        row = {
            "provider": "openai",
            "model": scorer.model,
            "dish_id": dish["dish_id"],
            "repeat": repeat,
            "scores": call.scores,
            "error": call.error or valid_error,
            "latency_s": round(call.latency_s, 3),
            "input_tokens": call.input_tokens,
            "output_tokens": call.output_tokens,
        }
        async with lock:
            with RUNS_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    todo = [
        (dish, r)
        for dish in sample
        for r in range(repeats)
        if ("openai", scorer.model, dish["dish_id"], r) not in done
    ]
    print(f"{scorer.model}: {len(todo)} calls")
    await asyncio.gather(*(one(dish, r) for dish, r in todo))


# ---------------------------------------------------------------- metrics


def _rank(values: np.ndarray) -> np.ndarray:
    """Average ranks (ties share their mean rank), for Spearman."""
    order = values.argsort(kind="stable")
    ranks = np.empty(len(values))
    ranks[order] = np.arange(len(values), dtype=float)
    for value in np.unique(values):
        mask = values == value
        ranks[mask] = ranks[mask].mean()
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    ra, rb = _rank(np.asarray(a, float)), _rank(np.asarray(b, float))
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else float("nan")


def _vector_metrics(pred: dict[int, np.ndarray], truth: dict[int, np.ndarray]) -> dict[str, Any]:
    ids = sorted(set(pred) & set(truth))
    if not ids:
        return {"n": 0}
    p = np.array([pred[i] for i in ids])
    t = np.array([truth[i] for i in ids])
    per_dim = {}
    for j, name in enumerate(DIMENSIONS):
        per_dim[name] = {
            "mae": float(np.abs(p[:, j] - t[:, j]).mean()),
            "spearman": spearman(p[:, j], t[:, j]),
        }
    rhos = [v["spearman"] for v in per_dim.values() if v["spearman"] is not None]
    return {
        "n": len(ids),
        "mae": float(np.abs(p - t).mean()),
        "within_0_25": float((np.abs(p - t) <= 0.25 + 1e-9).mean()),
        "mean_spearman": float(np.mean(rhos)) if rhos else None,
        "mean_cosine": float(np.nanmean([_cos(a, b) for a, b in zip(p, t, strict=True)])),
        "per_dim": per_dim,
    }


# Plain-text checks on the dish name (and description where noted): a dish matching the rule should
# reach the threshold on that dimension. They are a sanity floor, not ground truth.
KEYWORD_RULES: list[tuple[str, str, str, float]] = [
    # (rule id, dimension, regex on name + description, threshold)
    ("cay/ớt/sa tế → spicy ≥ 0.25", "spicy", r"\b(cay|ớt|sa tế|kim ?chi)\b", 0.25),
    ("tên có 'chua' → sour ≥ 0.5", "sour", r"^[^|]*\bchua\b", 0.5),
    ("tên có chiên/rán → fatty ≥ 0.5", "fatty", r"^[^|]*\b(chiên|rán)\b", 0.5),
    ("tên có nướng → aromatic ≥ 0.5", "aromatic", r"^[^|]*\bnướng\b", 0.5),
    ("tên có gỏi/nộm → fresh ≥ 0.5", "fresh", r"^[^|]*\b(gỏi|nộm)\b", 0.5),
    (
        "tên có chè/kem/flan/sinh tố → sweet ≥ 0.75",
        "sweet",
        r"^[^|]*\b(chè|kem|flan|sinh tố|bánh ngọt)\b",
        0.75,
    ),
]
NEGATED_SPICY = re.compile(r"\b(không|ít|chẳng) cay\b")


def _keyword_checks(sample, consensus: dict[int, np.ndarray]) -> list[dict[str, Any]]:
    results = []
    for rule, dim, pattern, threshold in KEYWORD_RULES:
        j = DIMENSIONS.index(dim)
        regex = re.compile(pattern)
        hits = []
        for dish in sample:
            # "|" separates the name from the description: rules anchored with ^[^|]* see the name.
            text = f"{dish['name']} | {dish['description'] or ''}".lower()
            if not regex.search(text):
                continue
            if dim == "spicy" and NEGATED_SPICY.search(text):
                continue
            if dish["dish_id"] in consensus:
                hits.append(consensus[dish["dish_id"]][j] >= threshold - 1e-9)
        results.append(
            {"rule": rule, "n": len(hits), "pass_rate": float(np.mean(hits)) if hits else None}
        )
    return results


def _read_gold(sample_ids: set[int]) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """Gold = mean of the annotators' filled files (data/gold/<name>.csv, not _template.csv)."""
    files = sorted(p for p in GOLD_DIR.glob("*.csv") if not p.name.startswith("_"))
    annotators: dict[str, dict[int, np.ndarray]] = {}
    for path in files:
        rows: dict[int, np.ndarray] = {}
        with path.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                try:
                    vec = np.array([float(row[d]) for d in DIMENSIONS])
                except (ValueError, KeyError, TypeError):
                    continue  # a row not labelled yet
                if int(row["dish_id"]) in sample_ids:
                    rows[int(row["dish_id"])] = vec
        if rows:
            annotators[path.stem] = rows
    if not annotators:
        return {}, {"annotators": []}
    ids = set.intersection(*(set(a) for a in annotators.values()))
    gold = {i: np.mean([a[i] for a in annotators.values()], axis=0) for i in ids}
    agreement = []
    for (na, a), (nb, b) in itertools.combinations(annotators.items(), 2):
        m = _vector_metrics(a, b)
        agreement.append({"pair": [na, nb], "mae": m["mae"], "mean_spearman": m["mean_spearman"]})
    return gold, {
        "annotators": list(annotators),
        "n_dishes": len(ids),
        "agreement": agreement,
    }


def metrics() -> dict[str, Any]:
    sample = read_json(SAMPLE_PATH)
    sample_ids = {d["dish_id"] for d in sample}
    production = {d["dish_id"]: np.array(d["production_vector"]) for d in sample}
    model = sample[0]["production_model"]
    items = [
        row
        for row in (json.loads(line) for line in RUNS_PATH.read_text("utf-8").splitlines())
        if row["dish_id"] in sample_ids and row["model"] == model
    ]
    if not items:
        raise SystemExit(f"no run of {model} in {RUNS_PATH}")
    gold, gold_info = _read_gold(sample_ids)
    price = _price()
    ok = [r for r in items if r["error"] is None]
    vectors: dict[int, list[np.ndarray]] = defaultdict(list)
    for r in ok:
        vectors[r["dish_id"]].append(np.array(vector_from_scores(r["scores"])))
    consensus = {i: np.mean(v, axis=0) for i, v in vectors.items()}

    repeated = [np.array(v) for v in vectors.values() if len(v) >= 2]
    stds = np.array([v.std(axis=0) for v in repeated]) if repeated else np.zeros((0, 12))
    pair_cos = [_cos(a, b) for v in repeated for a, b in itertools.combinations(v, 2)]
    identical = [all(np.array_equal(v[0], x) for x in v[1:]) for v in repeated]
    latency = np.array([r["latency_s"] for r in ok]) if ok else np.array([np.nan])
    t_in = [r["input_tokens"] for r in ok if r["input_tokens"] is not None]
    t_out = [r["output_tokens"] for r in ok if r["output_tokens"] is not None]
    cost = None
    if price and t_in and t_out:
        cost = (np.mean(t_in) * price[0] + np.mean(t_out) * price[1]) / 1e6
    errors: dict[str, int] = defaultdict(int)
    for r in items:
        if r["error"]:
            errors[r["error"].split(":")[0][:60]] += 1
    first_repeat = {
        r["dish_id"]: np.array(vector_from_scores(r["scores"])) for r in ok if r["repeat"] == 0
    }
    result = {
        "model": model,
        "sample_size": len(sample),
        "repeats": max(r["repeat"] for r in items) + 1,
        "calls": len(items),
        "failures": len(items) - len(ok),
        "failure_rate": (len(items) - len(ok)) / len(items),
        "errors": dict(errors),
        "dishes_scored": len(vectors),
        "latency_p50_s": float(np.nanpercentile(latency, 50)),
        "latency_p95_s": float(np.nanpercentile(latency, 95)),
        "mean_input_tokens": float(np.mean(t_in)) if t_in else None,
        "mean_output_tokens": float(np.mean(t_out)) if t_out else None,
        "cost_per_1000_dishes_usd": None if cost is None else cost * 1000,
        "stability": {
            "dishes_with_repeats": len(repeated),
            "mean_std": float(stds.mean()) if len(stds) else None,
            "per_dim_std": dict(zip(DIMENSIONS, stds.mean(0).tolist(), strict=True))
            if len(stds)
            else {},
            "identical_vector_rate": float(np.mean(identical)) if identical else None,
            "mean_pairwise_cosine": float(np.nanmean(pair_cos)) if pair_cos else None,
        },
        "vs_production": _vector_metrics(first_repeat, production),
        "vs_gold": _vector_metrics(consensus, gold) if gold else None,
        "keyword_checks": _keyword_checks(sample, consensus),
        "gold": gold_info,
    }
    write_json(METRICS_PATH, result)
    return result


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--size", type=int, default=SAMPLE_SIZE)
    p = sub.add_parser("run")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--concurrency", type=int, default=6)
    sub.add_parser("metrics")
    args = parser.parse_args()
    if args.cmd == "sample":
        asyncio.run(make_sample(args.size))
    elif args.cmd == "run":
        asyncio.run(run(args.repeats, args.concurrency))
    else:
        out = metrics()
        print(
            out["model"],
            "fail",
            out["failure_rate"],
            "std",
            out["stability"]["mean_std"],
            "vs prod MAE",
            out["vs_production"].get("mae"),
        )


if __name__ == "__main__":
    main()
