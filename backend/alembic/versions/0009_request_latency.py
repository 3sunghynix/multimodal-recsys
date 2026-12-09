"""recommend_requests.latency_ms — 요청별 응답 시간 (A/B p95 가드레일, 멘토 피드백)

Revision ID: 0009_request_latency
Revises: 0008_events_rating
Create Date: 2026-12-06

기존 행은 NULL (가드레일 계산에서 빠진다).
#97 (0008_events_rating) 이 먼저 머지되어 0008 → 0009 로 번호만 바꿈 (내용 동일).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0009_request_latency"
down_revision: Union[str, None] = "0008_events_rating"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("recommend_requests", sa.Column("latency_ms", sa.Float(), nullable=True))


def downgrade() -> None:
    op.drop_column("recommend_requests", "latency_ms")
