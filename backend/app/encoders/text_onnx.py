"""MiniLM 텍스트 인코더의 ONNX Runtime 버전 (보너스 과제 3 — 모델 경량화).

PyTorch SentenceTransformer 대비 CPU 추론을 2~3배 빠르게. API 가 같아서 TextEncoder 와
drop-in 교체 가능 (encode · pca_ready · reload_pca). 변환 파이프라인은 동일:
    tokenize → onnxruntime.run → mean pooling (attention mask) → L2 → PCA 256 → L2

- 모델 로드: tokenizer 는 Hugging Face transformers (toknization 비용 작음, 유지).
  가중치는 scripts/export_text_onnx.py 가 생성한 .onnx 파일.
- 수치 동등성: 상품 임베딩(items.text_embedding)이 PyTorch 로 뽑혔으므로 질의 인코딩도 같은
  분포여야 코사인 비교가 공정. 테스트에서 abs diff < 1e-3 확인.

실패 시 거동: ONNX 파일 없거나 로드 실패면 기본 PyTorch 경로 폴백 (OnnxTextEncoder 는 올리지 않고
TextEncoder 를 그대로 쓰도록 main.py 가 분기).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from ..services.search_core import project


class OnnxTextEncoder:
    """ONNX Runtime 로 MiniLM 을 돌리는 TextEncoder 호환 클래스."""

    def __init__(self, onnx_path: str, model_name: str,
                 pca_path: str | None = None, intra_threads: int = 1, max_length: int = 128):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self.model_name = model_name                              # 메트릭 · 로그용
        self.onnx_path = onnx_path
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # ORT 세션 옵션 — CPU 환경에서 재현 · 스레드 수 제어.
        so = ort.SessionOptions()
        so.intra_op_num_threads = intra_threads                   # 스레드 수 (settings.torch_threads 와 같은 역할)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        self._input_names = {i.name for i in self.session.get_inputs()}

        self.pca_mean: np.ndarray | None = None
        self.pca_components: np.ndarray | None = None
        self._pca_path = pca_path
        if pca_path and Path(pca_path).exists():
            npz = np.load(pca_path)
            self.pca_mean = npz["mean"].astype(np.float32)
            self.pca_components = npz["components"].astype(np.float32)
        elif pca_path:
            print(f"[주의] PCA 파일 없음: {pca_path} — POST /search 텍스트 질의는 503 으로 응답한다")

    @property
    def pca_ready(self) -> bool:
        return self.pca_mean is not None and self.pca_components is not None

    def encode(self, texts: list[str]) -> np.ndarray:
        """텍스트 → (n, pca_dim) L2 정규화. TextEncoder.encode 와 수치 동등 (abs diff < 1e-3)."""
        if not self.pca_ready:
            raise RuntimeError("PCA 변환 행렬이 로드되지 않았다 (pca_text_path 확인)")
        enc = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_length,
                             return_tensors="np")
        inputs = {"input_ids": enc["input_ids"].astype(np.int64),
                  "attention_mask": enc["attention_mask"].astype(np.int64)}
        if "token_type_ids" in self._input_names and "token_type_ids" in enc:
            inputs["token_type_ids"] = enc["token_type_ids"].astype(np.int64)
        token_embeddings = self.session.run(None, inputs)[0]       # (n, seq, hidden)
        # Mean pooling with attention mask (sentence-transformers 와 같은 공식)
        mask = inputs["attention_mask"][..., None].astype(np.float32)
        summed = (token_embeddings * mask).sum(axis=1)
        counts = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
        pooled = summed / counts
        # L2 정규화 (SentenceTransformer encode normalize_embeddings=True 와 등가)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        v = pooled / np.clip(norms, 1e-12, None)
        return project(v.astype(np.float32), self.pca_mean, self.pca_components)

    def reload_pca(self, pca_path: str | None = None) -> dict:
        """TextEncoder.reload_pca 와 동일 — PCA 행렬 재로드. ONNX 모델은 그대로."""
        path = pca_path or self._pca_path
        if not path:
            return {"status": "no_pca_path", "pca_ready": self.pca_ready}
        p = Path(path)
        if not p.exists():
            return {"status": "missing", "path": str(p), "pca_ready": self.pca_ready}
        try:
            npz = np.load(p)
            self.pca_mean = npz["mean"].astype(np.float32)
            self.pca_components = npz["components"].astype(np.float32)
        except Exception as error:                                  # noqa: BLE001
            return {"status": "error", "path": str(p), "error": f"{type(error).__name__}: {error}",
                    "pca_ready": self.pca_ready}
        self._pca_path = str(p)
        return {"status": "ok", "path": str(p), "dim": int(self.pca_components.shape[0]),
                "mtime": p.stat().st_mtime}


@lru_cache(maxsize=1)
def load_onnx_text_encoder(onnx_path: str, model_name: str,
                           pca_path: str | None = None, intra_threads: int = 1) -> OnnxTextEncoder:
    return OnnxTextEncoder(onnx_path, model_name, pca_path, intra_threads=intra_threads)
