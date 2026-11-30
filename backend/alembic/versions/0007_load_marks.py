"""load_marks — 데이터셋 적재 표시 (적재 이력 = 이 id 이하, #93 리뷰)

Revision ID: 0007_load_marks
Revises: 0006_item_badges
Create Date: 2026-11-30

이미 적재한 DB는 한 번 채운다: 첫 실시간 이벤트(session_id · request_id · is_setup 중 하나라도 있음) 직전 id,
없으면 마지막 id (적재 스크립트는 빈 DB에서만 돌고 적재 이벤트는 셋 다 없다). 재적재 · down -v 불필요.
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
    # 적재는 빈 DB에서만 돈다 (두 번째 적재는 막힘) → 적재 이력 = "첫 실시간 이벤트 직전"까지.
    # 실시간 이벤트 = session_id · request_id · is_setup 중 하나라도 있는 것 (적재 이벤트는 셋 다 없음).
    # 시뮬레이터 초기 이력(#88)은 is_setup 구매를 session_id 없이 보내므로 session_id만 보면 표시가 그 실행 끝으로 잡힌다 (#94 리뷰).
    op.execute("INSERT INTO load_marks (max_event_id, sources) "
               "SELECT COALESCE((SELECT min(id) - 1 FROM events "
               "                 WHERE session_id IS NOT NULL OR request_id IS NOT NULL OR is_setup), "
               "                (SELECT max(id) FROM events)), 'backfill' "
               "WHERE EXISTS (SELECT 1 FROM events)")


def downgrade() -> None:
    op.drop_table("load_marks")
