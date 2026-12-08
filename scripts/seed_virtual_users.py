"""Seeds virtual travelers who plan roadmaps, like / dislike dishes and review restaurants.

    python scripts/seed_virtual_users.py seed \\
        --core-database-url postgresql://angi_backend:backend_dev@localhost:5432/angi
    python scripts/seed_virtual_users.py clean \\
        --core-database-url postgresql://angi_backend:backend_dev@localhost:5432/angi

For a local or test database only: it writes schema core directly with the backend role, doing what
the use cases do.
- Accounts: active, verified TRAVELER accounts virtual.userNNN@angi.test that share one password
  (--password), so they can log in for a demo.
- Like / dislike (RM-13): every feedback belongs to an item of the user's own roadmap (one per
  item), and the dish counters grow in the same transaction. The dish_feedbacks trigger writes
  FEEDBACK_CREATED to the outbox, so reco receives the events through the backend's outbox worker
  as soon as the backend runs, exactly as for real users.
- Reviews (REV-01): one review per user and restaurant, linked to one of the user's roadmap items
  there. Rating statistics are recomputed from the visible reviews. Owner notifications are not
  created.

Behaviour. Each user has a hidden taste vector (the mean of 3 dish vectors, 30% eat no chili). Each
dish has a hidden quality, and each restaurant the mean of its dishes' quality plus noise. Users
mostly add dishes they expect to like, and like a dish with probability
sigmoid(1.5 · (z(cos(taste, dish)) + 0.5·quality + noise)), the model of evaluation/simulate.py. The
hidden values are written to evaluation/data/virtual_users_truth.json, so that an evaluation can
compare what reco learns with the truth.

Dish vectors are read from schema recommendation with the service's DATABASE_URL (read only).
`clean` deletes everything seeded and gives the dish counters back. Reco keeps the events it already
received: reset its schema if it must forget them.
"""

import argparse
import json
import sys
import uuid
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import bcrypt
import numpy as np
import psycopg

from app.core.config import get_settings

EMAIL = "virtual.user{:03d}@angi.test"
EMAIL_LIKE = "virtual.user%@angi.test"
DEFAULT_PASSWORD = "Angi@123456"
TRUTH_PATH = (
    Path(__file__).resolve().parent.parent / "evaluation" / "data" / "virtual_users_truth.json"
)

FAMILY = [
    "Nguyễn",
    "Trần",
    "Lê",
    "Phạm",
    "Hoàng",
    "Huỳnh",
    "Phan",
    "Vũ",
    "Võ",
    "Đặng",
    "Bùi",
    "Đỗ",
    "Hồ",
    "Ngô",
    "Dương",
    "Lý",
]
MIDDLE = [
    "Văn",
    "Thị",
    "Minh",
    "Thanh",
    "Ngọc",
    "Đức",
    "Quang",
    "Thu",
    "Hoài",
    "Gia",
    "Bảo",
    "Khánh",
]
GIVEN = [
    "An",
    "Bình",
    "Châu",
    "Dũng",
    "Giang",
    "Hà",
    "Hải",
    "Hạnh",
    "Hiếu",
    "Hoa",
    "Huy",
    "Hương",
    "Khoa",
    "Lan",
    "Linh",
    "Long",
    "Mai",
    "My",
    "Nam",
    "Ngân",
    "Nhung",
    "Phong",
    "Phúc",
    "Quân",
    "Quỳnh",
    "Sơn",
    "Tâm",
    "Thảo",
    "Trang",
    "Trung",
    "Tuấn",
    "Việt",
    "Vy",
    "Yến",
]
TRIP_TITLES = [
    "Ăn sập Hà Nội",
    "Food tour cuối tuần",
    "Khám phá ẩm thực phố cổ",
    "Hà Nội 3 ngày",
    "Đi ăn cùng gia đình",
    "Lịch trình ăn uống",
    "Tour ăn vặt",
    "Hà Nội mùa thu",
]
SLOTS = ["breakfast", "lunch", "dinner", "snack", "late_night"]
SLOT_WEIGHTS = [0.2, 0.3, 0.3, 0.15, 0.05]
REVIEWS = {
    5: [
        "Đồ ăn rất ngon, phục vụ nhanh, chắc chắn sẽ quay lại.",
        "Món nào cũng vừa miệng, giá hợp lý. Rất đáng thử!",
        "Quán sạch sẽ, nhân viên thân thiện, món ăn đậm đà.",
    ],
    4: [
        "Ngon, giá ổn, chỉ hơi đông vào giờ cao điểm.",
        "Món ăn khá ngon, không gian ổn. Sẽ giới thiệu cho bạn bè.",
        "Đồ ăn tươi, nêm nếm vừa phải, chờ món hơi lâu.",
    ],
    3: [
        "Bình thường, không có gì đặc biệt.",
        "Có món ngon có món chưa hợp khẩu vị lắm.",
        "Tạm được, giá hơi cao so với chất lượng.",
    ],
    2: [
        "Món ăn chưa ngon như kỳ vọng, phục vụ chậm.",
        "Hơi mặn và nhiều dầu mỡ, không hợp với mình.",
    ],
    1: [
        "Thất vọng, đồ ăn nguội và không sạch sẽ.",
        "Chờ rất lâu mà món không ngon, sẽ không quay lại.",
    ],
}


# ---------------------------------------------------------------- reading


def load_catalog(core: psycopg.Connection) -> list[dict[str, Any]]:
    """Dishes a traveler can add: active, available, of a verified, open and visible restaurant."""
    rows = core.execute(
        """
        SELECT d.id, d.restaurant_id
        FROM core.dishes d
        JOIN core.restaurants r ON r.id = d.restaurant_id
        WHERE d.status = 'active' AND d.is_available
          AND r.deleted_at IS NULL AND r.verification_status = 'verified'
          AND r.operating_status = 'open' AND r.moderation_status = 'visible'
        ORDER BY d.id
        """
    ).fetchall()
    return [{"dish_id": r[0], "restaurant_id": r[1]} for r in rows]


def load_vectors(reco_url: str) -> dict[int, np.ndarray]:
    with psycopg.connect(reco_url) as reco:
        rows = reco.execute(
            "SELECT dish_id, vec::text FROM recommendation.dish_vectors"
            " WHERE status = 'ready' AND vec IS NOT NULL"
        ).fetchall()
    return {r[0]: np.array([float(x) for x in r[1].strip("[]").split(",")]) for r in rows}


# ---------------------------------------------------------------- behaviour


def generate(catalog, vectors, count: int, seed: int, days: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    dishes = [d for d in catalog if d["dish_id"] in vectors]
    ids = np.array([d["dish_id"] for d in dishes])
    restaurant_of = np.array([d["restaurant_id"] for d in dishes])
    matrix = np.array([vectors[i] for i in ids])
    unit = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    quality = rng.normal(0, 1, len(ids))
    restaurants = sorted(set(restaurant_of.tolist()))
    r_quality = {
        r: float(quality[restaurant_of == r].mean() + rng.normal(0, 0.5)) for r in restaurants
    }
    now = datetime.now(UTC).replace(microsecond=0)

    users = []
    for n in range(1, count + 1):
        taste = matrix[rng.choice(len(ids), 3, replace=False)].mean(0)
        if rng.random() < 0.3:
            taste[5] = 0.0
        taste = np.clip(taste + rng.normal(0, 0.1, 12), 0, 1)
        cos = unit @ (taste / max(np.linalg.norm(taste), 1e-9))
        z = (cos - cos.mean()) / cos.std()
        expected = z + 0.5 * quality
        p_like = 1 / (1 + np.exp(-1.5 * (expected + rng.normal(0, 0.5, len(ids)))))
        # Users add dishes they expect to like, not at random.
        choose = np.exp(expected - expected.max())
        choose /= choose.sum()

        joined = now - timedelta(days=float(rng.uniform(7, days)))
        name = f"{rng.choice(FAMILY)} {rng.choice(MIDDLE)} {rng.choice(GIVEN)}"
        roadmaps = []
        used: set[int] = set()
        n_roadmaps = int(min(4, 1 + rng.poisson(0.8)))
        offsets = sorted(rng.uniform(0, (now - joined).days - 1, n_roadmaps))
        for r_index, offset in enumerate(offsets):
            created = joined + timedelta(days=float(offset))
            n_days = int(rng.integers(1, 4))
            plan_days = []
            for day in range(1, n_days + 1):
                items = []
                for _ in range(int(rng.integers(2, 5))):
                    k = int(rng.choice(len(ids), p=choose))
                    if int(ids[k]) in used:
                        continue
                    used.add(int(ids[k]))
                    rated_at = min(
                        now - timedelta(minutes=5),
                        created + timedelta(days=day - 1 + float(rng.uniform(0.3, 1.5))),
                    )
                    feedback = None
                    if rng.random() < 0.7:
                        feedback = 1 if rng.random() < p_like[k] else -1
                    items.append(
                        {
                            "dish_id": int(ids[k]),
                            "restaurant_id": int(restaurant_of[k]),
                            "meal_slot": str(rng.choice(SLOTS, p=SLOT_WEIGHTS)),
                            "feedback": feedback,
                            "rated_at": rated_at,
                        }
                    )
                plan_days.append(items)
            roadmaps.append(
                {
                    "title": f"{rng.choice(TRIP_TITLES)} #{r_index + 1}",
                    "created_at": created,
                    "start_date": (created + timedelta(days=1)).date(),
                    "days": plan_days,
                }
            )

        # One review per visited restaurant, for about half of them.
        visits: dict[int, list[dict]] = defaultdict(list)
        for roadmap in roadmaps:
            for day in roadmap["days"]:
                for item in day:
                    visits[item["restaurant_id"]].append(item)
        reviews = []
        for restaurant_id, items in visits.items():
            if rng.random() >= 0.45:
                continue
            votes = [i["feedback"] for i in items if i["feedback"] is not None]
            mood = float(np.mean(votes)) if votes else 0.0
            rating = int(
                np.clip(
                    round(3.3 + 0.7 * r_quality[restaurant_id] + 1.0 * mood + rng.normal(0, 0.6)),
                    1,
                    5,
                )
            )
            content = None if rng.random() < 0.3 else str(rng.choice(REVIEWS[rating]))
            anchor = items[int(rng.integers(len(items)))]
            reviews.append(
                {
                    "restaurant_id": restaurant_id,
                    "rating": rating,
                    "content": content,
                    "item": anchor,
                    "created_at": min(
                        now - timedelta(minutes=1),
                        max(i["rated_at"] for i in items) + timedelta(hours=2),
                    ),
                }
            )
        users.append(
            {
                "email": EMAIL.format(n),
                "display_name": name,
                "joined": joined,
                "taste": taste,
                "roadmaps": roadmaps,
                "reviews": reviews,
            }
        )
    return {
        "users": users,
        "quality": dict(zip(ids.tolist(), quality.tolist(), strict=True)),
        "restaurant_quality": r_quality,
    }


# ---------------------------------------------------------------- writing


def seed(core_url: str, count: int, seed_value: int, days: int, password: str) -> None:
    settings = get_settings()
    reco_url = "postgresql://" + settings.database_url.split("://", 1)[1]
    with psycopg.connect(core_url) as core:
        existing = core.execute(
            "SELECT count(*) FROM core.users WHERE email LIKE %s", (EMAIL_LIKE,)
        ).fetchone()[0]
        if existing:
            raise SystemExit(f"{existing} virtual users already exist; run 'clean' first.")
        catalog = load_catalog(core)
        vectors = load_vectors(reco_url)
        world = generate(catalog, vectors, count, seed_value, days)
        role_id = core.execute("SELECT id FROM core.roles WHERE code = 'TRAVELER'").fetchone()[0]
        password_hash = bcrypt.hashpw(password.encode(), bcrypt.gensalt(11, prefix=b"2a")).decode()

        feedbacks = reviews = items_total = roadmaps_total = 0
        like_delta: dict[int, int] = defaultdict(int)
        dislike_delta: dict[int, int] = defaultdict(int)
        touched_restaurants: set[int] = set()
        with core.transaction(), core.cursor() as cur:
            for user in world["users"]:
                user_id = cur.execute(
                    """
                    INSERT INTO core.users (email, role_id, password_hash, display_name,
                        email_verified_at, status, created_at, updated_at)
                    VALUES (%s, %s, %s, %s, %s, 'active', %s, %s) RETURNING id
                    """,
                    (
                        user["email"],
                        role_id,
                        password_hash,
                        user["display_name"],
                        user["joined"],
                        user["joined"],
                        user["joined"],
                    ),
                ).fetchone()[0]
                user["user_id"] = user_id
                for roadmap in user["roadmaps"]:
                    roadmap_id = cur.execute(
                        """
                        INSERT INTO core.roadmaps (user_id, title, start_date, num_days,
                            created_at, origin_mode, destination_province)
                        VALUES (%s, %s, %s, %s, %s, 'none', 'Thành phố Hà Nội') RETURNING id
                        """,
                        (
                            user_id,
                            roadmap["title"],
                            roadmap["start_date"],
                            len(roadmap["days"]),
                            roadmap["created_at"],
                        ),
                    ).fetchone()[0]
                    roadmaps_total += 1
                    for day_number, items in enumerate(roadmap["days"], start=1):
                        day_id = cur.execute(
                            "INSERT INTO core.roadmap_days (roadmap_id, day_number)"
                            " VALUES (%s, %s) RETURNING id",
                            (roadmap_id, day_number),
                        ).fetchone()[0]
                        for order, item in enumerate(items):
                            item["item_id"] = cur.execute(
                                """
                                INSERT INTO core.roadmap_items (roadmap_day_id, dish_id, meal_slot,
                                    sort_order, source, created_at, updated_at)
                                VALUES (%s, %s, %s, %s, 'manual', %s, %s) RETURNING id
                                """,
                                (
                                    day_id,
                                    item["dish_id"],
                                    item["meal_slot"],
                                    order,
                                    roadmap["created_at"],
                                    roadmap["created_at"],
                                ),
                            ).fetchone()[0]
                            items_total += 1
                            if item["feedback"] is None:
                                continue
                            # The trigger writes FEEDBACK_CREATED to the outbox (RECO-04).
                            cur.execute(
                                """
                                INSERT INTO core.dish_feedbacks (event_uuid, user_id, dish_id,
                                    value, roadmap_item_id, created_at)
                                VALUES (%s, %s, %s, %s, %s, %s)
                                """,
                                (
                                    uuid.uuid4(),
                                    user_id,
                                    item["dish_id"],
                                    item["feedback"],
                                    item["item_id"],
                                    item["rated_at"],
                                ),
                            )
                            feedbacks += 1
                            if item["feedback"] == 1:
                                like_delta[item["dish_id"]] += 1
                            else:
                                dislike_delta[item["dish_id"]] += 1
                for review in user["reviews"]:
                    cur.execute(
                        """
                        INSERT INTO core.restaurant_reviews (restaurant_id, user_id, rating,
                            content, roadmap_item_id, status, created_at)
                        VALUES (%s, %s, %s, %s, %s, 'visible', %s)
                        """,
                        (
                            review["restaurant_id"],
                            user_id,
                            review["rating"],
                            review["content"],
                            review["item"]["item_id"],
                            review["created_at"],
                        ),
                    )
                    reviews += 1
                    touched_restaurants.add(review["restaurant_id"])

            for dish_id in set(like_delta) | set(dislike_delta):
                cur.execute(
                    "UPDATE core.dishes SET like_count = like_count + %s,"
                    " dislike_count = dislike_count + %s WHERE id = %s",
                    (like_delta[dish_id], dislike_delta[dish_id], dish_id),
                )
            recompute_ratings(cur, touched_restaurants)

    write_truth(world)
    likes = sum(like_delta.values())
    print(f"{len(world['users'])} users, {roadmaps_total} roadmaps, {items_total} items")
    print(
        f"{feedbacks} feedbacks ({likes} like, {feedbacks - likes} dislike)"
        f" -> outbox FEEDBACK_CREATED, sent to reco by the backend's outbox worker"
    )
    print(f"{reviews} reviews on {len(touched_restaurants)} restaurants")
    print(
        f"login: virtual.user001@angi.test … {EMAIL.format(len(world['users']))}"
        f" / password {password!r}"
    )
    print(f"truth -> {TRUTH_PATH}")


def recompute_ratings(cur: psycopg.Cursor, restaurant_ids: set[int]) -> None:
    """REV-01: rating_count and rating_avg (2 decimals, half away from zero) of visible reviews."""
    if not restaurant_ids:
        return
    cur.execute(
        """
        UPDATE core.restaurants r
        SET rating_count = s.n, rating_avg = s.avg
        FROM (
            SELECT r2.id,
                   count(v.id) AS n,
                   COALESCE(round(avg(v.rating)::numeric, 2), 0) AS avg
            FROM core.restaurants r2
            LEFT JOIN core.restaurant_reviews v
                   ON v.restaurant_id = r2.id AND v.status = 'visible'
            WHERE r2.id = ANY(%s)
            GROUP BY r2.id
        ) s
        WHERE r.id = s.id
        """,
        (list(restaurant_ids),),
    )


def write_truth(world: dict[str, Any]) -> None:
    TRUTH_PATH.parent.mkdir(parents=True, exist_ok=True)
    TRUTH_PATH.write_text(
        json.dumps(
            {
                "model": "P(like) = sigmoid(1.5 · (z(cos(taste, dish)) + 0.5·quality + N(0, 0.5)))",
                "users": [
                    {
                        "user_id": u["user_id"],
                        "email": u["email"],
                        "taste": [round(float(x), 4) for x in u["taste"]],
                    }
                    for u in world["users"]
                ],
                "dish_quality": {str(k): round(v, 4) for k, v in world["quality"].items()},
                "restaurant_quality": {
                    str(k): round(v, 4) for k, v in world["restaurant_quality"].items()
                },
            },
            ensure_ascii=False,
            indent=1,
        ),
        "utf-8",
    )


def clean(core_url: str) -> None:
    with psycopg.connect(core_url) as core, core.transaction(), core.cursor() as cur:
        user_ids = [
            r[0]
            for r in cur.execute(
                "SELECT id FROM core.users WHERE email LIKE %s", (EMAIL_LIKE,)
            ).fetchall()
        ]
        if not user_ids:
            print("no virtual users")
            return
        counts = cur.execute(
            """
            SELECT dish_id, count(*) FILTER (WHERE value = 1), count(*) FILTER (WHERE value = -1)
            FROM core.dish_feedbacks WHERE user_id = ANY(%s) GROUP BY dish_id
            """,
            (user_ids,),
        ).fetchall()
        restaurants = {
            r[0]
            for r in cur.execute(
                "SELECT DISTINCT restaurant_id FROM core.restaurant_reviews"
                " WHERE user_id = ANY(%s)",
                (user_ids,),
            ).fetchall()
        }
        cur.execute("DELETE FROM core.restaurant_reviews WHERE user_id = ANY(%s)", (user_ids,))
        cur.execute("DELETE FROM core.dish_feedbacks WHERE user_id = ANY(%s)", (user_ids,))
        for dish_id, likes, dislikes in counts:
            cur.execute(
                "UPDATE core.dishes SET like_count = GREATEST(like_count - %s, 0),"
                " dislike_count = GREATEST(dislike_count - %s, 0) WHERE id = %s",
                (likes, dislikes, dish_id),
            )
        cur.execute(
            """
            DELETE FROM core.roadmap_items WHERE roadmap_day_id IN (
                SELECT d.id FROM core.roadmap_days d JOIN core.roadmaps r ON r.id = d.roadmap_id
                WHERE r.user_id = ANY(%s))
            """,
            (user_ids,),
        )
        cur.execute(
            "DELETE FROM core.roadmap_days WHERE roadmap_id IN"
            " (SELECT id FROM core.roadmaps WHERE user_id = ANY(%s))",
            (user_ids,),
        )
        cur.execute("DELETE FROM core.roadmaps WHERE user_id = ANY(%s)", (user_ids,))
        cur.execute("DELETE FROM core.users WHERE id = ANY(%s)", (user_ids,))
        recompute_ratings(cur, restaurants)
    print(f"removed {len(user_ids)} virtual users with their roadmaps, feedbacks and reviews")
    print("reco keeps the feedback events it already received (schema recommendation)")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["seed", "clean"])
    parser.add_argument("--core-database-url", required=True, help="backend role, schema core")
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--days", type=int, default=60, help="history spread over this many days")
    parser.add_argument("--password", default=DEFAULT_PASSWORD)
    args = parser.parse_args()
    if args.command == "seed":
        seed(args.core_database_url, args.count, args.seed, args.days, args.password)
    else:
        clean(args.core_database_url)


if __name__ == "__main__":
    main()
