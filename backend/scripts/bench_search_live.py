"""/search 전체 응답 시간 벤치마크 (보너스 과제 3 — ONNX vs PyTorch 비교용).

외부에서 HTTP 로 서버 측정 latency_ms 를 읽어 p50/p95/p99 집계. 서버의 text_encoder_backend
(health 로 확인) 를 바꾸면서 두 번 돌려 비교한다.

실행 (호스트에서):
    py -3.11 backend/scripts/bench_search_live.py --iters 100 --base http://localhost:8001
"""
from __future__ import annotations

import argparse
import statistics

import requests

QUERIES = [
    "검정 니트", "red summer dress", "하이웨이스트 청바지", "running shoes",
    "10만원 이하 가죽자켓", "white t-shirt", "trench coat for winter",
    "pink floral dress", "sneakers for men", "linen shirt women",
]


def run(base: str, iters: int, warmup: int) -> dict:
    sess = requests.Session()
    for _ in range(warmup):
        sess.post(f"{base}/search", data={"q": QUERIES[0], "k": 20})
    times: list[float] = []
    for i in range(iters):
        r = sess.post(f"{base}/search", data={"q": QUERIES[i % len(QUERIES)], "k": 20}).json()
        times.append(float(r["latency_ms"]))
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8001")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    a = ap.parse_args()
    health = requests.get(f"{a.base}/health").json()
    backend = health.get("text_encoder_backend", "?")
    print(f"* backend = {backend} · iters = {a.iters} · warmup = {a.warmup}")
    r = run(a.base, a.iters, a.warmup)
    for k in ("p50", "p95", "p99", "mean", "min", "max"):
        print(f"  {k:<6} = {r[k]:>7.1f} ms")


if __name__ == "__main__":
    main()
