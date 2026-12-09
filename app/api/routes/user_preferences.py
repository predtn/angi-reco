"""Read-only preference snapshot used to initialize a conversation."""

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Path
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.ontology import ONTOLOGY_VERSION
from app.db.session import get_session
from app.models import AlgorithmConfig, UserPreferenceVector
from app.services.dish_vectors import dish_mean_vector
from app.services.scoring import Params

router = APIRouter(tags=["users"])


class UserPreferenceResponse(BaseModel):
    user_id: int
    ontology_version: int
    vec: list[float] | None
    updated_at: datetime | None
    # μ, the mean dish vector, when the active config_version ranks Explicit by the cosine around
    # it (config 7, explicit_norm = centered_minmax_cosine); null otherwise. A conversation vector
    # is then compared with dishes by its difference from μ, so the backend builds it around μ.
    center: list[float] | None = None


@router.get("/users/{user_id}/preferences", response_model=UserPreferenceResponse)
async def get_preferences(
    user_id: Annotated[int, Path(gt=0)],
    session: Annotated[AsyncSession, Depends(get_session)],
) -> UserPreferenceResponse:
    row = await session.get(UserPreferenceVector, user_id)
    config = await session.scalar(select(AlgorithmConfig).where(AlgorithmConfig.is_active))
    centered = config is not None and Params.from_config(config.params).centered
    return UserPreferenceResponse(
        user_id=user_id,
        ontology_version=ONTOLOGY_VERSION,
        vec=None if row is None or row.vec is None else [float(v) for v in row.vec],
        updated_at=None if row is None else row.updated_at,
        center=await dish_mean_vector(session) if centered else None,
    )
