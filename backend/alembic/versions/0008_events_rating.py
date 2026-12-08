"""events.rating — 구매 후 평점 (C6, 1~5점)

Revision ID: 0008_events_rating
Revises: 0007_load_marks
Create Date: 2026-11-30

새 열이라 기존 이벤트는 rating=NULL (= 평점 없음, 기존처럼 UME 이력에 포함).
1~2점 상품은 UME 고객 벡터 입력에서 제외 (recommenders/ume.py).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0008_events_rating"
down_revision: Union[str, None] = "0007_load_marks"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("events", sa.Column("rating", sa.Integer(), nullable=True))


def downgrade() -> None:
    op.drop_column("events", "rating")
