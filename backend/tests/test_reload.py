"""D2 운영 중 재로드: PCA 파일을 교체하고 POST /admin/reload 를 부르면 재시작 없이 반영된다.

CLIP · MiniLM 모델 로드는 느려서 (수 초 + HF Hub), 여기서는 가짜 encoder stub 을 app.state 에 꽂아
`reload_pca` 로직만 확인한다. 실제 모델까지 포함한 end-to-end 는 별도 환경에서 수동 (docs).
"""
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app import db as app_db
from app.config import settings
from app.encoders.clip_image import ClipImageEncoder
from app.encoders.text import TextEncoder
from app.main import app
from app.services import catalog_index
from scripts.seed_sample import seed


@pytest.fixture(autouse=True)
def _no_encoders(monkeypatch):
    monkeypatch.setattr(settings, "load_image_encoder", False)
    monkeypatch.setattr(settings, "load_text_encoder", False)


@pytest.fixture()
def client(tmp_path):
    engine = app_db.make_engine(f"sqlite:///{tmp_path / 'r.db'}")
    Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    app_db.init_db(engine)
    with Session() as s:
        seed(s)

    def override():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[app_db.get_db] = override
    yield TestClient(app)
    app.dependency_overrides.clear()


def _write_pca(path: Path, mean_value: float, dim_in: int = 4, dim_out: int = 2) -> Path:
    mean = np.full(dim_in, mean_value, np.float32)
    components = np.eye(dim_out, dim_in, dtype=np.float32)
    np.savez(path, mean=mean, components=components)
    return path


# ─── 저수준: reload_pca 메서드 (전체 CLIP 모델 로드 없이 __init__ 를 우회해 생성) ────────

def _stub_clip(pca_path: str | None) -> ClipImageEncoder:
    """CLIP 모델 로드를 건너뛴 ClipImageEncoder — 테스트 전용. reload_pca 만 검증."""
    enc = ClipImageEncoder.__new__(ClipImageEncoder)
    enc.model_name = "stub"
    enc.device = "cpu"
    enc.model = enc.preprocess = enc._tokenizer = None
    enc.pca_mean = enc.pca_components = None
    enc._pca_path = pca_path
    if pca_path and Path(pca_path).exists():
        npz = np.load(pca_path)
        enc.pca_mean = npz["mean"].astype(np.float32)
        enc.pca_components = npz["components"].astype(np.float32)
    return enc


def _stub_text(pca_path: str | None) -> TextEncoder:
    enc = TextEncoder.__new__(TextEncoder)
    enc.model_name = "stub"
    enc.model = None
    enc.pca_mean = enc.pca_components = None
    enc._pca_path = pca_path
    if pca_path and Path(pca_path).exists():
        npz = np.load(pca_path)
        enc.pca_mean = npz["mean"].astype(np.float32)
        enc.pca_components = npz["components"].astype(np.float32)
    return enc


def test_reload_pca_swaps_matrices_in_place(tmp_path):
    """같은 경로에 새 .npz 를 쓰고 reload_pca 호출 → mean · components 가 바뀐다."""
    p = _write_pca(tmp_path / "pca.npz", mean_value=1.0)
    enc = _stub_clip(str(p))
    assert enc.pca_mean[0] == pytest.approx(1.0)
    _write_pca(p, mean_value=5.0)                                        # 같은 파일을 덮어씀
    result = enc.reload_pca()
    assert result["status"] == "ok" and result["dim"] == 2
    assert enc.pca_mean[0] == pytest.approx(5.0)


def test_reload_pca_missing_file_keeps_previous_matrices(tmp_path):
    """새 경로를 줬는데 파일이 없으면 기존 PCA 를 그대로 둔다 (503 안 뜨도록)."""
    p = _write_pca(tmp_path / "pca.npz", mean_value=1.0)
    enc = _stub_clip(str(p))
    result = enc.reload_pca(str(tmp_path / "없음.npz"))
    assert result["status"] == "missing" and enc.pca_mean[0] == pytest.approx(1.0)


def test_reload_pca_corrupt_file_keeps_previous(tmp_path):
    """npz 로드가 실패해도 기존 PCA 유지 + error status 반환."""
    p = _write_pca(tmp_path / "pca.npz", mean_value=1.0)
    enc = _stub_clip(str(p))
    p.write_bytes(b"not a valid npz")
    result = enc.reload_pca()
    assert result["status"] == "error" and "error" in result
    assert enc.pca_mean[0] == pytest.approx(1.0) and enc.pca_ready


def test_text_encoder_reload_pca_same_pattern(tmp_path):
    """TextEncoder 도 같은 reload_pca 계약을 따른다."""
    p = _write_pca(tmp_path / "pca.npz", mean_value=2.0)
    enc = _stub_text(str(p))
    _write_pca(p, mean_value=9.0)
    result = enc.reload_pca()
    assert result["status"] == "ok" and enc.pca_mean[0] == pytest.approx(9.0)


# ─── 엔드포인트: POST /admin/reload ─────────────────────────────────────

def test_reload_endpoint_reports_per_component_status(client, monkeypatch, tmp_path):
    """app.state 에 stub encoder 를 꽂고 엔드포인트가 각 항목별 상태를 돌려주는지."""
    p = _write_pca(tmp_path / "img.npz", mean_value=1.0)
    img = _stub_clip(str(p))
    txt = _stub_text(None)                                               # 텍스트 인코더는 로드 안 된 상황
    monkeypatch.setattr(settings, "pca_image_path", str(p))
    monkeypatch.setattr(settings, "pca_text_path", "")
    app.state.image_encoder = img
    app.state.text_encoder = txt

    r = client.post("/reload")
    body = r.json()
    assert r.status_code == 200
    assert body["image_encoder"]["status"] == "ok" and body["image_encoder"]["dim"] == 2
    assert body["text_encoder"]["status"] == "no_pca_path"
    assert body["ume_towers"]["status"] == "cache_cleared"
    assert body["catalog_index"]["status"] == "invalidated"

    # 상태 유지가 확실하도록 cleanup
    app.state.image_encoder = None
    app.state.text_encoder = None


def test_reload_endpoint_requires_admin_key_when_set(client, monkeypatch):
    """ADMIN_API_KEY 설정 상태에서는 X-Admin-Key 없으면 401 (B4 와 같은 보호)."""
    monkeypatch.setattr(settings, "admin_api_key", "test-key")
    app.state.image_encoder = None
    app.state.text_encoder = None
    assert client.post("/reload").status_code == 401
    assert client.post("/reload", headers={"X-Admin-Key": "test-key"}).status_code == 200


def test_catalog_index_invalidate_clears_cache():
    """invalidate() 가 _cache 를 지워 다음 get_index() 가 다시 읽게 한다."""
    catalog_index._cache["key"] = ("x",)
    catalog_index._cache["index"] = object()
    catalog_index.invalidate()
    assert catalog_index._cache["key"] is None and catalog_index._cache["index"] is None
