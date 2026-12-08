"""잠재 취향(latent taste) — 시뮬레이터 고객이 상품의 "생김새"를 보고 반응하게 한다.

왜 필요한가
  기존 선호 점수(브랜드 · 가격 · 재구매 · 새로움 · 인기)는 서비스 랭커의 피처와 거의 같다. 출제자(시뮬레이터)와
  수험생(추천 모델)이 같은 채점 기준표를 보는 셈이라, A/B에서 이겨도 "기준표를 맞혔다" 이상을 말하기 어렵다.
  또 기존 점수에는 이미지 정보가 전혀 없어서 멀티모달 추천의 가치를 시뮬레이터가 볼 수 없다.

무엇을 하나
  점수 = (1 − s_taste − s_noise) × 규칙 점수            ← 기존 preference_weights (그대로)
       + s_taste × taste_affinity(고객, 상품)          ← 이미지 임베딩 공간에서 고객 취향과 상품의 가까움
       + s_noise × idiosyncratic_affinity(고객, 상품)  ← 어떤 모델도 알 수 없는 개인 고유 선호 (고정 난수)

  - 취향 벡터 t_u = L2( L2(초기 이력 임베딩 평균) + idiosyncrasy × r_u ),  r_u = 고객별 고정 무작위 단위벡터.
    이력이 없으면(눈팅형 일부) t_u = r_u.
  - taste_affinity = Φ((cos(t_u, e_i) − μ_u) / σ_u). μ_u · σ_u는 고정 참조 상품 표본에서 잰 그 고객의 cos 분포
    → 0 ~ 1, 0.5 = 그 고객에게 평균적인 상품. 임베딩이 없는 상품(사진 없음)은 0.5 (중립)로 두고 센다.
  - idiosyncratic_affinity = (seed, 고객, 상품) 해시 → [0, 1) 균등. 같은 고객이 같은 상품을 보면 언제나 같은 값.

핵심 규칙: 서비스 모델과 **다른 인코더**의 임베딩을 쓴다 (기본 DINOv2). 서비스와 같은 FashionSigLIP 임베딩을 넣으면
  순환이 다시 생긴다 — 그 조건은 "서비스 모델에 가장 유리한 상한"으로만 비교에 쓰고, info.json의
  shares_service_encoder 로 결과에 표시한다.

임베딩 폴더 형식 (simulator/build_taste_embeddings.py 가 만든다)
  embeddings.npy  float32 (N, d)
  keys.json       ["amazon:10003", "hm:42", ...]  — N개, engine/data.item_key 와 같은 형식
  info.json       {"encoder": ..., "shares_service_encoder": bool, ...}
"""
from __future__ import annotations

import json
import math
import threading
from pathlib import Path

import numpy as np

from .data import derived_seed

FEATURES = ("taste_affinity", "idiosyncratic_affinity")


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def hash_uniform(seed, *parts) -> float:
    """(seed, parts) → [0, 1) 균등. Generator를 만들지 않아 상품마다 불러도 빠르다."""
    return (derived_seed(seed, *parts) >> 11) * 2.0 ** -53


class TasteSpace:
    """잠재 취향 계산기. 스레드 안전 (server_run --workers)."""

    def __init__(self, embeddings: np.ndarray, keys: list[str], info: dict, settings: dict, seed: int):
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or len(keys) != len(embeddings) or not len(keys):
            raise ValueError("taste embeddings: (N, d) 행렬과 N개 key가 필요합니다")
        if len(set(keys)) != len(keys):
            raise ValueError("taste embeddings: 중복 key")
        if not np.isfinite(embeddings).all():
            raise ValueError("taste embeddings: NaN/inf 포함")
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        if (norms == 0).any():
            raise ValueError("taste embeddings: 0 벡터 포함")
        self.matrix = embeddings / norms
        self.index = {k: i for i, k in enumerate(keys)}
        self.info = dict(info)
        self.settings = settings
        self.seed = seed
        self.idiosyncrasy = float(settings["idiosyncrasy"])
        self.sigma_floor = float(settings.get("sigma_floor", 1e-3))
        n_ref = min(int(settings["reference_items"]), len(keys))
        ref = np.random.default_rng(derived_seed(seed, "taste_reference")).choice(len(keys), size=n_ref, replace=False)
        self.reference = self.matrix[np.sort(ref)]
        self._customers: dict[str, tuple[np.ndarray, float, float]] = {}
        self._lock = threading.Lock()
        self.stats = {"lookups": 0, "missing_item_embedding": 0, "customers_without_history_embedding": 0}

    @classmethod
    def load(cls, directory, settings: dict, seed: int) -> "TasteSpace":
        directory = Path(directory)
        embeddings = np.load(directory / "embeddings.npy")
        keys = json.loads((directory / "keys.json").read_text(encoding="utf-8"))
        info_path = directory / "info.json"
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
        if "encoder" not in info or "shares_service_encoder" not in info:
            raise ValueError(f"{info_path}: encoder · shares_service_encoder 가 필요합니다 (어떤 조건의 실험인지 기록)")
        info["directory"] = str(directory)
        return cls(embeddings, keys, info, settings, seed)

    # ---- 고객 ----
    def _customer(self, customer: dict) -> tuple[np.ndarray, float, float]:
        cid = customer["customer_id"]
        cached = self._customers.get(cid)
        if cached is not None:
            return cached
        d = self.matrix.shape[1]
        r = _unit(np.random.default_rng(derived_seed(self.seed, "taste_direction", cid)).standard_normal(d))
        rows = [self.index[k] for k in customer.get("initial_purchase_keys", []) if k in self.index]
        if rows:
            vector = _unit(_unit(self.matrix[rows].mean(axis=0)) + self.idiosyncrasy * r)
        else:
            vector = r
        cos = self.reference @ vector
        state = (vector.astype(np.float32), float(cos.mean()), max(float(cos.std()), self.sigma_floor))
        with self._lock:
            self._customers[cid] = state
            if not rows:
                self.stats["customers_without_history_embedding"] += 1
        return state

    def customer_vector(self, customer: dict) -> np.ndarray:
        return self._customer(customer)[0]

    # ---- 피처 ----
    def taste_affinity(self, customer: dict, item_key: str) -> float:
        row = self.index.get(item_key)
        with self._lock:
            self.stats["lookups"] += 1
            if row is None:
                self.stats["missing_item_embedding"] += 1
        if row is None:
            return 0.5
        vector, mu, sigma = self._customer(customer)
        z = (float(self.matrix[row] @ vector) - mu) / sigma
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    def idiosyncratic_affinity(self, customer: dict, item_key: str) -> float:
        return hash_uniform(self.seed, "idiosyncratic", customer["customer_id"], item_key)

    def features(self, customer: dict, item_key: str) -> dict:
        return {"taste_affinity": self.taste_affinity(customer, item_key),
                "idiosyncratic_affinity": self.idiosyncratic_affinity(customer, item_key)}

    def shares(self, persona_spec: dict) -> tuple[float, float]:
        return float(persona_spec.get("taste_share", self.settings["default_taste_share"])), float(self.settings["noise_share"])

    def blend(self, rule_score: float, taste_features: dict, persona_spec: dict) -> float:
        s_taste, s_noise = self.shares(persona_spec)
        return ((1.0 - s_taste - s_noise) * rule_score + s_taste * taste_features["taste_affinity"]
                + s_noise * taste_features["idiosyncratic_affinity"])

    def summary(self) -> dict:
        with self._lock:
            stats = dict(self.stats)
        coverage = 1 - stats["missing_item_embedding"] / stats["lookups"] if stats["lookups"] else None
        return {"encoder": self.info.get("encoder"), "shares_service_encoder": self.info.get("shares_service_encoder"),
                "directory": self.info.get("directory"), "items_with_embedding": len(self.index),
                "dim": int(self.matrix.shape[1]), "settings": self.settings, "impression_coverage": coverage, **stats}


# 리뷰 반영 (#104): 보정본 yaml 에 taste_model 섹션이 없어도 --taste-embeddings 가 돌아가도록 기본값 제공.
# personas.yaml v0.3 의 taste_model 과 **같은 값**. 보정본에 명시하지 않으면 이 값이 쓰이며 경고가 1 회 출력된다.
DEFAULT_TASTE_MODEL = {
    "status": "synthetic_uncalibrated_proposal",
    "default_taste_share": 0.3,
    "noise_share": 0.15,
    "idiosyncrasy": 0.5,
    "reference_items": 2048,
    "sigma_floor": 0.001,
}


def load_taste(directory, config: dict, seed: int) -> TasteSpace | None:
    """--taste-embeddings 가 없으면 None (기존 규칙 점수만 — 조건 (a)).

    config 에 `taste_model` 이 없으면 DEFAULT_TASTE_MODEL 을 쓴다 (리뷰 반영 — 보정본 yaml
    호환성). 페르소나별 `taste_share` 도 없으면 default_taste_share 로 떨어진다.
    """
    if directory is None:
        return None
    settings = config.get("taste_model")
    if not settings:
        import warnings
        warnings.warn(
            "config 에 taste_model 설정이 없어 기본값(synthetic_uncalibrated_proposal)을 씁니다. "
            "보정본 yaml 에 taste_model 섹션을 명시하는 게 권장됩니다.",
            UserWarning, stacklevel=2,
        )
        settings = dict(DEFAULT_TASTE_MODEL)
    return TasteSpace.load(directory, settings, seed)
