"""load_marks — 데이터셋 적재 표시 (적재 이력 = 이 id 이하, #93 리뷰)

Revision ID: 0007_load_marks
Revises: 0006_item_badges
Create Date: 2026-11-30

이미 적재한 DB는 한 번 채운다: session_id · request_id가 둘 다 없는 이벤트의 마지막 id (적재 이벤트는 둘 다 없고,
쇼핑 화면 · 시뮬레이터 이벤트는 session_id를 붙인다). 재적재 · down -v 불필요.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0007_load_marks"
down_revision: Union[str, None] = "0006_item_badges"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "load_marks",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("max_event_id", sa.Integer(), nullable=False),
        sa.Column("sources", sa.String(64), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now(), nullable=False),
    )
    op.execute("INSERT INTO load_marks (max_event_id, sources) "
               "SELECT max(id), 'backfill' FROM events WHERE session_id IS NULL AND request_id IS NULL "
               "HAVING max(id) IS NOT NULL")


def downgrade() -> None:
    op.drop_table("load_marks")
