"""MiniLM 텍스트 인코더를 ONNX 로 내보낸다 (보너스 과제 3).

변환 대상: sentence-transformers/all-MiniLM-L6-v2 의 transformer 부분 (BERT 계열).
풀링 · L2 · PCA 는 OnnxTextEncoder 가 Python/numpy 로 처리 — 상수 그래프 경량화 유지.

실행:
    docker compose exec api python -m scripts.export_text_onnx \
        --model sentence-transformers/all-MiniLM-L6-v2 \
        --out /data/models/minilm.onnx

산출: `.onnx` 파일 (≈ 90 MB). settings.text_encoder_onnx_path 에 맞추면 서버 시작 시 ONNX
런타임이 PyTorch 대신 뜬다.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def export(model_name: str, out_path: Path, opset: int = 17, max_length: int = 128) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()

    # dummy input 으로 그래프 traced. padding/attention_mask 모두 포함해야 서빙 시에도 같은 shape.
    dummy = tokenizer(["hello world"], padding="max_length", max_length=max_length,
                      truncation=True, return_tensors="pt")
    input_names = ["input_ids", "attention_mask"]
    inputs = (dummy["input_ids"], dummy["attention_mask"])
    if "token_type_ids" in dummy:
        inputs = (dummy["input_ids"], dummy["attention_mask"], dummy["token_type_ids"])
        input_names.append("token_type_ids")

    print(f"[export] model={model_name} max_length={max_length} opset={opset}")
    print(f"[export] out={out_path}")

    torch.onnx.export(
        model, inputs, out_path.as_posix(),
        input_names=input_names,
        output_names=["last_hidden_state"],
        dynamic_axes={
            "input_ids":      {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            **({"token_type_ids": {0: "batch", 1: "seq"}} if "token_type_ids" in dummy else {}),
            "last_hidden_state": {0: "batch", 1: "seq"},
        },
        opset_version=opset, do_constant_folding=True,
    )

    # 수치 동등성 확인 — 동일 입력으로 PyTorch vs ONNX 결과 비교
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(out_path.as_posix(), so, providers=["CPUExecutionProvider"])

    test_texts = ["검정 니트", "red summer dress", "comfortable running shoes"]
    enc = tokenizer(test_texts, padding=True, truncation=True, max_length=max_length,
                    return_tensors="pt")
    with torch.no_grad():
        torch_out = model(**enc).last_hidden_state.numpy()
    ort_in = {k: v.numpy().astype(np.int64) for k, v in enc.items() if k in input_names}
    onnx_out = sess.run(None, ort_in)[0]
    diff = float(np.max(np.abs(torch_out - onnx_out)))
    print(f"[export] torch vs onnx max abs diff = {diff:.2e} (< 1e-3 이면 OK)")

    # 간단 bench — 같은 입력을 100회 돌려 CPU 추론 속도 비교
    t0 = time.perf_counter()
    for _ in range(100):
        with torch.no_grad():
            model(**enc)
    pt_ms = (time.perf_counter() - t0) * 10          # 100회 → ms 환산
    t0 = time.perf_counter()
    for _ in range(100):
        sess.run(None, ort_in)
    onnx_ms = (time.perf_counter() - t0) * 10
    print(f"[export] bench (batch={len(test_texts)}, seq={enc['input_ids'].shape[1]}, 100회 평균):")
    print(f"           PyTorch  = {pt_ms:.2f} ms / call")
    print(f"           ONNX     = {onnx_ms:.2f} ms / call")
    print(f"           speedup  = {pt_ms / onnx_ms:.2f}x")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--out", type=Path, default=Path("/data/models/minilm.onnx"))
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--max-length", type=int, default=128)
    a = ap.parse_args()
    export(a.model, a.out, opset=a.opset, max_length=a.max_length)


if __name__ == "__main__":
    main()
