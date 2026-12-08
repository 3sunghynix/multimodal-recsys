"""ONNX 텍스트 인코더 수치 동등성 테스트 (보너스 과제 3).

- 모델 파일이 있을 때만 실행 (CI 환경에서 기본 skip).
- 같은 질의에 대해 PyTorch 와 ONNX 가 동일 결과 (abs diff < 1e-3) 를 내야 /search 결과가 바뀌지 않는다.
- OnnxTextEncoder 는 TextEncoder 와 같은 API (encode · pca_ready · reload_pca) 를 가진다.
"""
import os
from pathlib import Path

import numpy as np
import pytest


ONNX_PATH = os.environ.get("ONNX_TEXT_PATH", "/data/models/minilm.onnx")
PCA_PATH = os.environ.get("PCA_TEXT_PATH", "/data/embeddings/v2/pca_text.npz")
MODEL = os.environ.get("TEXT_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

pytestmark = pytest.mark.skipif(
    not (Path(ONNX_PATH).exists() and Path(PCA_PATH).exists()),
    reason=f"ONNX ({ONNX_PATH}) 또는 PCA ({PCA_PATH}) 파일 없음 — docker 환경에서만 돈다",
)

QUERIES = [
    "검정 니트", "red summer dress", "comfortable running shoes",
    "하이웨이스트 청바지", "white t-shirt",
]


@pytest.fixture(scope="module")
def pt_encoder():
    from app.encoders.text import TextEncoder
    return TextEncoder(MODEL, PCA_PATH)


@pytest.fixture(scope="module")
def onnx_encoder():
    from app.encoders.text_onnx import OnnxTextEncoder
    return OnnxTextEncoder(ONNX_PATH, MODEL, PCA_PATH)


def test_onnx_output_matches_pytorch_within_tolerance(pt_encoder, onnx_encoder):
    v_pt = pt_encoder.encode(QUERIES)
    v_onnx = onnx_encoder.encode(QUERIES)
    assert v_pt.shape == v_onnx.shape
    max_diff = float(np.max(np.abs(v_pt - v_onnx)))
    assert max_diff < 1e-3, f"max abs diff {max_diff} 가 허용치(1e-3) 초과"


def test_onnx_output_is_l2_normalized(onnx_encoder):
    """PCA 적용 후 L2 정규화됐는지 — search_core 의 코사인이 내적으로 축약되는 전제."""
    v = onnx_encoder.encode(QUERIES)
    norms = np.linalg.norm(v, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5), f"L2 norm 이 1 이 아님: {norms}"


def test_onnx_cosine_similarity_matches_pytorch(pt_encoder, onnx_encoder):
    """실제 검색 품질 지표 — 같은 질의쌍의 코사인이 보존되는지 (abs diff < 1e-4)."""
    v_pt = pt_encoder.encode(QUERIES)
    v_onnx = onnx_encoder.encode(QUERIES)
    cos_pt = v_pt @ v_pt.T
    cos_onnx = v_onnx @ v_onnx.T
    assert np.max(np.abs(cos_pt - cos_onnx)) < 1e-4


def test_onnx_api_compatible_with_pytorch_encoder(onnx_encoder):
    """TextEncoder drop-in 호환 — pca_ready · reload_pca · encode 존재."""
    assert onnx_encoder.pca_ready
    assert hasattr(onnx_encoder, "encode") and callable(onnx_encoder.encode)
    assert hasattr(onnx_encoder, "reload_pca") and callable(onnx_encoder.reload_pca)
    r = onnx_encoder.reload_pca()           # 같은 파일 재로드 — 성공
    assert r["status"] == "ok"
