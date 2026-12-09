"""관리자 기능: 모델 레지스트리(등록 · 교체 버튼), A/B 실험(생성 · 중지 · 그룹별 지표 · 통계 검정).

쓰기 엔드포인트 (POST /models · /models/{id}/activate · /experiments · /experiments/{id}/stop · /reload) 는
`require_admin` 로 보호 — `settings.admin_api_key` 가 설정되어 있으면 `X-Admin-Key` 헤더 필수 (B4)."""
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from .. import recommenders
from ..config import settings
from ..db import get_db
from ..models import Event, Experiment, ModelVersion, RecommendRequest
from ..schemas import (ABComparison, ExperimentIn, ExperimentOut, ExperimentStats,
                       ModelVersionIn, ModelVersionOut, VariantMetrics)
from ..services.ab_analysis import UserCounts, VariantData, analyze
from ..services.admin_auth import require_admin
from ..services.catalog_index import invalidate as invalidate_catalog
from ..services.stats import two_proportion_z, wilson_ci_95

SIG_LEVEL = 0.05                            # 유의수준 (양측). significant = p_value < SIG_LEVEL

router = APIRouter(tags=["admin"])


@router.get("/models", response_model=list[ModelVersionOut])
def list_models(db: Session = Depends(get_db)):
    return db.scalars(select(ModelVersion).order_by(ModelVersion.id)).all()


@router.get("/models/available")
def available_models():
    return sorted(recommenders.REGISTRY)


@router.post("/models", response_model=ModelVersionOut, status_code=201,
             dependencies=[Depends(require_admin)])
def create_model(m: ModelVersionIn, db: Session = Depends(get_db)):
    if m.name not in recommenders.REGISTRY:
        raise HTTPException(422, f"등록되지 않은 모델: {m.name} (가능: {sorted(recommenders.REGISTRY)})")
    mv = ModelVersion(**m.model_dump())
    db.add(mv)
    db.commit()
    db.refresh(mv)
    return mv


@router.post("/models/{model_id}/activate", response_model=ModelVersionOut,
             dependencies=[Depends(require_admin)])
def activate_model(model_id: int, db: Session = Depends(get_db)):
    """대시보드 '이 모델로 교체' 버튼. 기존 active는 candidate로 내린다."""
    mv = db.get(ModelVersion, model_id)
    if mv is None:
        raise HTTPException(404, f"모델 없음: {model_id}")
    for other in db.scalars(select(ModelVersion).where(ModelVersion.status == "active")):
        other.status = "candidate"
    mv.status = "active"
    db.commit()
    db.refresh(mv)
    return mv


@router.post("/experiments", response_model=ExperimentOut, status_code=201,
             dependencies=[Depends(require_admin)])
def create_experiment(e: ExperimentIn, db: Session = Depends(get_db)):
    for v in e.variants:
        if db.get(ModelVersion, v.model_version_id) is None:
            raise HTTPException(422, f"모델 없음: {v.model_version_id}")
    for running in db.scalars(select(Experiment).where(Experiment.status == "running")):
        running.status = "stopped"           # 동시에 하나만 진행
    exp = Experiment(name=e.name, variants=[v.model_dump() for v in e.variants])
    db.add(exp)
    db.commit()
    db.refresh(exp)
    return exp


@router.get("/experiments", response_model=list[ExperimentOut])
def list_experiments(db: Session = Depends(get_db)):
    return db.scalars(select(Experiment).order_by(Experiment.id.desc())).all()


@router.post("/experiments/{exp_id}/stop", response_model=ExperimentOut,
             dependencies=[Depends(require_admin)])
def stop_experiment(exp_id: int, db: Session = Depends(get_db)):
    exp = db.get(Experiment, exp_id)
    if exp is None:
        raise HTTPException(404, f"실험 없음: {exp_id}")
    exp.status = "stopped"
    db.commit()
    db.refresh(exp)
    return exp


@router.post("/reload", dependencies=[Depends(require_admin)])
def reload_runtime(request: Request) -> dict:
    """D2: 운영 중 서버 재시작 없이 런타임 상태 재로드.
      · 이미지/텍스트 인코더 PCA (.npz) — 파일만 다시 읽음, CLIP·MiniLM 모델은 그대로 (수 ms)
      · 카탈로그 색인 캐시 무효화 — 다음 /search · /recommend 요청에서 DB 에서 다시 읽음
      · UME 타워 가중치 LRU 비우기 — 같은 경로에 새 weights.npz 가 덮였을 때 집어 올리기 위함

    모델 교체 (POST /models/{id}/activate) 는 별도 — 이 엔드포인트는 "파일 자체는 그대로인 모델이 참조하는 보조 산출물" 재로드용.
    각 항목이 독립 try/except — 하나 실패해도 나머지는 재로드. 반환 dict 로 항목별 status 보고."""
    out: dict = {}
    img = getattr(request.app.state, "image_encoder", None)
    out["image_encoder"] = img.reload_pca(settings.pca_image_path) if img else {"status": "not_loaded"}
    txt = getattr(request.app.state, "text_encoder", None)
    out["text_encoder"] = txt.reload_pca(settings.pca_text_path) if txt else {"status": "not_loaded"}
    try:
        from ..recommenders.ume import load_tower
        load_tower.cache_clear()
        out["ume_towers"] = {"status": "cache_cleared"}
    except Exception as error:                                  # noqa: BLE001
        out["ume_towers"] = {"status": "error", "error": f"{type(error).__name__}: {error}"}
    invalidate_catalog()
    out["catalog_index"] = {"status": "invalidated"}
    return out


def _variant_counts(db: Session, exp_id: int) -> list[VariantMetrics]:
    """실험 그룹별 집계 — is_setup=True 이벤트(신규 고객 초기 이력 주입)는 제외.
    사전조건: 실험이 존재한다는 호출자 측 보장."""
    base = (Event.experiment_id == exp_id) & (Event.is_setup == False)   # noqa: E712
    rows = db.execute(select(Event.variant, Event.type, func.count())
                      .where(base).group_by(Event.variant, Event.type)).all()
    agg: dict[str | None, dict[str, int]] = {}
    for variant, typ, n in rows:
        agg.setdefault(variant, {})[typ] = n
    users = dict(db.execute(select(Event.variant, func.count(func.distinct(Event.user_id)))
                            .where(base).group_by(Event.variant)).all())
    out: list[VariantMetrics] = []
    for variant, c in sorted(agg.items(), key=lambda x: str(x[0])):
        imp, clk = c.get("view", 0), c.get("click", 0)
        out.append(VariantMetrics(
            variant=str(variant), users=users.get(variant, 0),
            impressions=imp, clicks=clk, purchases=c.get("purchase", 0),
            ctr=clk / imp if imp else 0.0,
            ctr_ci_95=wilson_ci_95(clk, imp),
        ))
    return out


@router.get("/experiments/{exp_id}/metrics", response_model=list[VariantMetrics])
def experiment_metrics(exp_id: int, db: Session = Depends(get_db)):
    """그룹별 노출(view) · 클릭 · 구매 · CTR 과 CTR 의 Wilson 95% CI.
    통계 검정 (p-value · lift · diff CI) 은 /experiments/{id}/stats 에서."""
    if db.get(Experiment, exp_id) is None:
        raise HTTPException(404, f"실험 없음: {exp_id}")
    return _variant_counts(db, exp_id)


def _comparisons(variants: list[VariantMetrics]) -> list[ABComparison]:
    """2개 이상 변량이 있으면 알파벳 순 첫 변량을 baseline 으로, 나머지와 CTR · CVR 각각 2-prop z-test.
    CVR 은 purchases/impressions. 변량 하나뿐이거나 impressions=0 조합은 건너뜀."""
    if len(variants) < 2:
        return []
    baseline, *rest = variants
    comps: list[ABComparison] = []
    for treatment in rest:
        for metric, b_num, t_num in (
            ("ctr", baseline.clicks, treatment.clicks),
            ("cvr", baseline.purchases, treatment.purchases),
        ):
            b_den, t_den = baseline.impressions, treatment.impressions
            if b_den == 0 or t_den == 0:
                continue                     # 노출이 없으면 비교 자체가 성립 안 함 — 건너뜀
            res = two_proportion_z(b_num, b_den, t_num, t_den)
            comps.append(ABComparison(
                metric=metric,
                baseline=baseline.variant, treatment=treatment.variant,
                baseline_rate=b_num / b_den, treatment_rate=t_num / t_den,
                diff=res["diff"], lift=res["lift"], diff_ci_95=res["diff_ci_95"],
                p_value=res["p_value"], test="two_proportion_z",
                significant=res["p_value"] < SIG_LEVEL,
            ))
    return comps


_TYPE_FIELD = {"view": "views", "click": "clicks", "add_to_cart": "carts", "purchase": "purchases"}


def _analysis_data(db: Session, exp: Experiment) -> list[VariantData]:
    """B3 분석용 고객 단위 집계 + 요청 단위(빈 슬롯) 집계. 그룹 순서는 이름 알파벳 순 (기존 baseline 규칙)."""
    data = {v["name"]: VariantData(name=v["name"], weight=float(v.get("weight", 1.0))) for v in exp.variants}
    base = (Event.experiment_id == exp.id) & (Event.is_setup == False)   # noqa: E712
    rows = db.execute(select(Event.variant, Event.user_id, Event.type, func.count())
                      .where(base, Event.type.in_(list(_TYPE_FIELD))).group_by(Event.variant, Event.user_id, Event.type)).all()
    for variant, user_id, typ, n in rows:
        if variant in data:
            u = data[variant].users.setdefault(user_id, UserCounts())
            setattr(u, _TYPE_FIELD[typ], n)
    req = db.execute(select(RecommendRequest.variant, func.count(),
                            func.sum(case((func.json_array_length(RecommendRequest.item_ids) < RecommendRequest.k, 1), else_=0)))
                     .where(RecommendRequest.experiment_id == exp.id).group_by(RecommendRequest.variant)).all()
    for variant, n, short in req:
        if variant in data:
            data[variant].requests, data[variant].short_requests = int(n), int(short or 0)
    for variant, ms in db.execute(select(RecommendRequest.variant, RecommendRequest.latency_ms)
                                  .where(RecommendRequest.experiment_id == exp.id, RecommendRequest.latency_ms.is_not(None))):
        if variant in data:
            data[variant].latencies_ms.append(float(ms))
    return [data[k] for k in sorted(data)]


@router.get("/experiments/{exp_id}/stats", response_model=ExperimentStats)
def experiment_stats(exp_id: int, db: Session = Depends(get_db),
                     mde: float = Query(0.10, gt=0, lt=1, description="표본 수 계산용 상대 MDE (주 지표 기준률 대비, 기본 10%)"),
                     power: float = Query(0.8, gt=0.5, lt=1, description="목표 검정력")):
    """A/B 통계 검정 (명세 4.5). 그룹별 집계 + 그룹 간 두 비율 Z-test (CTR · CVR).
    각 비교는 diff · lift · 차이의 95% CI · p-value · significant (p<0.05) 를 돌려준다.

    baseline 은 변량명 알파벳 순 첫 번째. 변량이 셋 이상이면 baseline 과 각각 1:1 비교.
    is_setup=True (초기 이력) 는 집계에서 제외.

    analysis (B3): 고객 단위 주 지표(클릭 고객 비율) · 보조 지표(CTR delta method · 장바구니 · 구매, Holm/BH) ·
    가드레일(SRM · 구매 비열등성 · 빈 슬롯) · 표본 수 · 판정. 판정은 이 값으로 한다 (노출 단위 Z-test 는 참고)."""
    exp = db.get(Experiment, exp_id)
    if exp is None:
        raise HTTPException(404, f"실험 없음: {exp_id}")
    variants = _variant_counts(db, exp_id)
    return ExperimentStats(
        experiment_id=exp.id, experiment_name=exp.name,
        variants=variants, comparisons=_comparisons(variants),
        analysis=analyze(_analysis_data(db, exp), alpha=SIG_LEVEL, power=power, mde_rel=mde),
    )
