"""이벤트를 어디에 세는가 — 서비스 통계(인기)와 재학습 카운터가 같은 규칙을 쓰도록 한 곳에 모은다.

- 노출(impression): 추천 목록에 보인 상품 = `type="view"` + `request_id` 있음 (이벤트연결규약 결정 3).
  "보여 줬다"는 기록이지 고객의 관심이 아니므로 인기 집계에 넣지 않는다 — 넣으면 많이 보여 준 상품이
  더 인기 상품이 되는 되먹임이 생긴다. 상세 페이지 조회(`request_id` 없는 view)는 센다.
- 시뮬레이터 고객(`users.source = "sim"`): 재학습 · A/B 실험용 가상 행동이다. 서비스 인기 통계에서는 뺀다
  (`settings.popularity_include_sim`으로 켤 수 있음). 시뮬레이터 구매는 현재 시각이라 H&M "최근 7일" 인기 창을
  통째로 차지하기 때문이다. 재학습 데이터 · 카운터에는 그대로 들어간다.
- 기준 시각(dataset_end): 인기 "최근 N일" 창 · 학습형 랭커 경과일(t_ref) · 구매 로그 배지의 기준은 **적재한 데이터셋 이력**
  (적재 표시 `load_marks`의 이벤트 id 이하, 표시가 없으면 `session_id` 없는 이벤트)의 마지막 구매 시각으로 고정한다. 화면 · 시뮬레이터 · 데모 이벤트는 모두 `session_id`를 붙이므로
  (이벤트연결규약 결정 2) 현재 시각(2026) 구매가 2020년 데이터의 창을 옮기지 않는다 — 구매 버튼 한 번에 H&M 인기 점수가 전부
  바뀌던 문제 (#90 리뷰, 시뮬레이터를 뺀 #74와 같은 이유). 실시간 구매는 그 창 밖이라 인기에 안 들어가고, 고객의 장기 이력
  (UME 입력)으로 다음 추천에 반영된다. `session_id` 없이 `/events`를 직접 부르면 적재 이력으로 취급되니 데모는 붙여서 보낸다.
- 재학습 카운터: 학습 정답으로 쓰는 종류(TRAINING_TYPES = recsys.retrain.WEIGHTS)만 센다 — trainer는 new_log_count,
  CT 루프는 /metrics/log-delta?types=click,add_to_cart,purchase (#70). 노출 view만으로 "새 로그 1만 건"이 차서
  학습할 것 없는 재학습이 돌지 않게 한다.
- dataset_end 캐시: 적재 이력 전체에서 MAX를 구해 한 번에 약 400ms (이벤트 약 140만). 신규 고객 추천(트렌딩 창)이
  요청마다 데이터셋 수만큼 불러 1초를 넘겼다. settings.popularity_cache_s > 0 이면 결과를 재사용한다. 적재 표시가 있으면
  값은 그 표시(이벤트 id 상한)로 정해지므로 표시가 바뀔 때까지 (최대 END_CACHE_MAX_S), 없으면 popularity_cache_s 동안.
"""
import threading
import time

from sqlalchemy import func, or_, select
from sqlalchemy.sql import Select

from ..config import settings
from ..models import Event, Item, LoadMark, User

TRAINING_TYPES = ("purchase", "add_to_cart", "click")
END_CACHE_MAX_S = 600.0                                             # 적재 표시가 같아도 이 시간 뒤에는 다시 구한다 (안전장치)

_end_cache: dict = {}
_end_lock = threading.Lock()


def not_impression():
    """노출 view(추천 목록 표시)가 아닌 이벤트."""
    return or_(Event.type != "view", Event.request_id.is_(None))


def service_users(q: Select) -> Select:
    """시뮬레이터 고객 이벤트를 뺀다 (settings.popularity_include_sim이면 그대로). q는 Event를 FROM에 둔 select."""
    if settings.popularity_include_sim:
        return q
    return q.join(User, User.id == Event.user_id).where(User.source != "sim")


def loaded_max_event_id(db) -> int | None:
    """적재 표시(load_marks)의 마지막 이벤트 id. 표시가 없으면 None."""
    return db.scalar(select(func.max(LoadMark.max_event_id)))


_UNSET = object()


def loaded_history(db, mark=_UNSET):
    """적재한 데이터셋 이력. 적재 표시가 있으면 그 id 이하 (클라이언트 동작과 무관), 없으면 session_id 없는 이벤트
    (화면 · 시뮬레이터 · 데모 이벤트는 session_id를 붙인다 — 붙이지 않은 /events 직접 호출은 적재 이력으로 잘못 셀 수 있다).
    mark: 이미 읽은 loaded_max_event_id (주면 다시 조회하지 않는다)."""
    if mark is _UNSET:
        mark = loaded_max_event_id(db)
    return Event.id <= mark if mark is not None else Event.session_id.is_(None)


def dataset_end(db, source: str):
    """그 데이터셋 적재 이력의 마지막 서비스 구매 시각 (비 setup · 시뮬레이터 제외 · session_id 없음). 없으면 None.
    인기 창 · 랭커 t_ref · 구매 로그 배지가 같은 값을 쓴다. popularity_cache_s > 0 이면 캐시 (모듈 docstring)."""
    mark = loaded_max_event_id(db)
    ttl = float(settings.popularity_cache_s or 0)
    if ttl <= 0:
        return _dataset_end(db, source, mark)
    key = (str(db.bind.url), source, mark, bool(settings.popularity_include_sim))
    now = time.monotonic()
    with _end_lock:
        hit = _end_cache.get(key)
    max_age = END_CACHE_MAX_S if mark is not None else ttl
    if hit is None or now - hit[0] > max_age:
        hit = (now, _dataset_end(db, source, mark))
        with _end_lock:
            if len(_end_cache) > 64:
                _end_cache.clear()
            _end_cache[key] = hit
    return hit[1]


def _dataset_end(db, source: str, mark):
    return db.scalar(service_users(select(func.max(Event.created_at)).join(Item, Item.id == Event.item_id)
                                   .where(Event.type == "purchase", Item.source == source, Event.is_setup == False,  # noqa: E712
                                          loaded_history(db, mark))))
