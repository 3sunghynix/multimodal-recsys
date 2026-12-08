"""PyTorch vs ONNX 텍스트 인코더 추론 속도 비교 (보너스 과제 3).

같은 질의 배치를 두 백엔드에 각각 N 회 돌려 p50 / p95 / 평균을 재고 수치 동등성(abs diff)
도 함께 확인한다.

실행:
    docker compose exec api python -m scripts.bench_text_encoder \
        --onnx /data/models/minilm.onnx --iters 200
"""
from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import numpy as np


QUERIES = [
    "검정 니트", "red summer dress", "comfortable running shoes",
    "하이웨이스트 청바지", "white t-shirt", "10만원 이하 가죽자켓",
    "trench coat for winter", "핑크 플리츠 미니스커트", "sneakers for men",
    "linen shirt women",
]


def measure(encode_fn, iters: int, warmup: int = 10) -> dict:
    # warm up (JIT · page cache 등 안정화)
    for _ in range(warmup):
        encode_fn(QUERIES[:1])
    # 실제 배치=1 추론 (서빙 시 매 요청마다 하나씩 들어옴)
    times = []
    for i in range(iters):
        q = QUERIES[i % len(QUERIES)]
        t0 = time.perf_counter()
        encode_fn([q])
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {
        "p50": statistics.median(times),
        "p95": times[int(len(times) * 0.95)],
        "p99": times[int(len(times) * 0.99)],
        "mean": statistics.mean(times),
        "min": times[0],
        "max": times[-1],
        "n": iters,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--pca", default="/data/embeddings/v2/pca_text.npz")
    ap.add_argument("--onnx", type=Path, default=Path("/data/models/minilm.onnx"))
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    from app.encoders.text import TextEncoder
    from app.encoders.text_onnx import OnnxTextEncoder
    import torch

    torch.set_num_threads(a.threads)

    print(f"▸ 설정: iters={a.iters} · threads={a.threads} · batch=1 (서빙과 같은 조건)")
    print(f"▸ PyTorch MiniLM 로딩…")
    pt = TextEncoder(a.model, a.pca)
    print(f"▸ ONNX {a.onnx} 로딩…")
    onnx_enc = OnnxTextEncoder(a.onnx.as_posix(), a.model, a.pca, intra_threads=a.threads)

    # 수치 동등성
    v_pt = pt.encode(QUERIES)
    v_onnx = onnx_enc.encode(QUERIES)
    diff = float(np.max(np.abs(v_pt - v_onnx)))
    cos = float(np.mean([np.dot(a_, b_) for a_, b_ in zip(v_pt, v_onnx)]))
    print(f"▸ 수치 동등성: max abs diff = {diff:.2e} · mean cos = {cos:.6f}")
    if diff > 1e-3:
        print(f"  ⚠ diff > 1e-3 — 변환이 손실됐을 수 있음. opset/tokenizer 확인.")

    print(f"\n▸ PyTorch bench (iters={a.iters})…")
    pt_stats = measure(pt.encode, a.iters)
    print(f"▸ ONNX bench (iters={a.iters})…")
    onnx_stats = measure(onnx_enc.encode, a.iters)

    print(f"\n{'지표':<10}{'PyTorch':>14}{'ONNX':>14}{'speedup':>12}")
    print("-" * 50)
    for k in ("p50", "p95", "p99", "mean", "min", "max"):
        sp = pt_stats[k] / onnx_stats[k] if onnx_stats[k] > 0 else float("inf")
        print(f"{k:<10}{pt_stats[k]:>11.2f}ms{onnx_stats[k]:>11.2f}ms{sp:>11.2f}x")
    print(f"{'count':<10}{pt_stats['n']:>14}{onnx_stats['n']:>14}")


if __name__ == "__main__":
    main()
