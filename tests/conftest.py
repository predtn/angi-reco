import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Connection, Engine, create_engine, text
from sqlalchemy.exc import OperationalError

# Settings are read when app.main is imported, so the defaults must exist before any test
# module imports the app. Real values (CI, a local .env) take precedence.
os.environ.setdefault("DATABASE_URL", "postgresql://angi_reco:reco_dev@localhost:5432/angi")
os.environ.setdefault("RECO_API_KEY", "test-only-reco-api-key-0123456789abcdef")
os.environ.setdefault("ENVIRONMENT", "test")

from app.core.config import get_settings  # noqa: E402  (needs the defaults above)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def api_key() -> str:
    return os.environ["RECO_API_KEY"]


@pytest.fixture(scope="session")
def migrated_engine() -> Iterator[Engine]:
    """Database at the latest migration. Tests using it are skipped when no database is reachable,
    unless RECO_DB_TESTS=required (CI), where that is a failure."""
    url = get_settings().sync_database_url
    engine = create_engine(url, connect_args={"connect_timeout": 3})
    try:
        with engine.connect():
            pass
    except OperationalError as exc:
        engine.dispose()
        message = f"Database not reachable ({url.render_as_string()}): {exc.orig}"
        if os.environ.get("RECO_DB_TESTS") == "required":
            pytest.fail(message)
        pytest.skip(message)

    # No ini file: alembic.ini would reconfigure logging for the whole test run.
    config = Config()
    config.set_main_option("script_location", str(ROOT / "alembic"))
    command.upgrade(config, "head")
    yield engine
    engine.dispose()


@pytest.fixture
def db(migrated_engine: Engine) -> Iterator[Connection]:
    """Connection inside a transaction that is rolled back after the test."""
    with migrated_engine.connect() as connection:
        transaction = connection.begin()
        try:
            yield connection
        finally:
            transaction.rollback()


def set_active_config(engine: Engine, version: int) -> None:
    """Switches the active config_version. The unique index on is_active is checked row by row:
    everything off first, then one on."""
    with engine.begin() as connection:
        connection.execute(
            text("UPDATE recommendation.algorithm_configs SET is_active = false WHERE is_active")
        )
        connection.execute(
            text(
                "UPDATE recommendation.algorithm_configs SET is_active = true"
                " WHERE config_version = :v"
            ),
            {"v": version},
        )


@pytest.fixture
def config_1(migrated_engine: Engine) -> Iterator[None]:
    """config_version 1 is active during the test, whatever the database runs; the version active
    before comes back afterwards. For tests that check the numbers of the Design Ver1.x formulas
    (β_u = β_s = 0.03, convex mix, plain Wilson); the later versions have their own tests."""
    with migrated_engine.connect() as connection:
        active = connection.execute(
            text("SELECT config_version FROM recommendation.algorithm_configs WHERE is_active")
        ).scalar_one()
    set_active_config(migrated_engine, 1)
    try:
        yield
    finally:
        set_active_config(migrated_engine, active)


@pytest.fixture(autouse=True)
def no_real_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """The app under test never builds the OpenAI scorer, even when a developer's .env has a key:
    the background loop would otherwise call OpenAI (and spend money) at startup. Tests that need
    a scorer set app.state.dish_scorer to a fake."""
    monkeypatch.setattr("app.main.create_scorer", lambda settings: None)
