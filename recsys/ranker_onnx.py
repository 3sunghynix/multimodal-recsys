"""보너스 3 — DeepFM 랭커 ONNX 변환 · 추론 속도 비교 (PyTorch vs onnxruntime, 참고로 GBDT).

랭커 폴더(model.joblib = DeepFMClassifier)의 네트워크를 ONNX 로 내보내고, 서빙과 같은 조건
(후보 300개 한 번에, 한 스레드, services/ranker.predict 와 같은 전처리 포함)으로 요청당 추론 시간을 잰다.
--write 를 주면 model.onnx 를 랭커 폴더에 두고, 그러면 서빙(services/ranker.py)이 onnxruntime 으로 추론한다.
결과(docs/project/ranker_onnx.json, 2026-12-08): 이 크기(38KB)에서는 PyTorch 가 중앙값이 더 빨라 서빙 기본은 PyTorch
(model.onnx 를 두지 않음). ONNX 는 꼬리 지연 · torch 없는 서빙 이미지가 필요할 때 쓴다 — 추천모델설계.md "DeepFM 랭커".

입력 특성: DB 없이 재현되게 학습 분위수 구간 안에서 고르게 뽑은 값 (열마다 10% 결측). 지연은 값과 무관하고,
두 런타임의 출력 차이(최대 절대 오차)도 같은 입력으로 확인한다.

실행: docker compose --profile trainer run --rm trainer python -m recsys.ranker_onnx \
        --model /data/models/ranker_dfm/hm --gbdt /data/models/ranker/hm --write --out /data/ranker_onnx.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/app")
from app.services.ranker import FEATURES, MODEL_FILE, META_FILE  # noqa: E402


def features(model, n: int, rng) -> np.ndarray:
    X = np.empty((n, model.n_features_in_))
    for j, e in enumerate(model.edges_):
        lo, hi = (float(e[0]), float(e[-1])) if len(e) else (0.0, 1.0)
        pad = (hi - lo) * 0.1 + 1e-3
        X[:, j] = rng.uniform(lo - pad, hi + pad, n)
        X[rng.random(n) < 0.1, j] = np.nan
    return X


def timeit(fn, X, reps: int) -> dict:
    for _ in range(10):
        fn(X)
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(X)
        t.append((time.perf_counter() - t0) * 1e3)
    return {"p50_ms": round(float(np.percentile(t, 50)), 3), "p95_ms": round(float(np.percentile(t, 95)), 3),
            "mean_ms": round(float(np.mean(t)), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/models/ranker_dfm/hm")
    ap.add_argument("--gbdt", default=None, help="참고 비교용 GBDT 랭커 폴더")
    ap.add_argument("--n", type=int, default=300, help="요청당 후보 수 (ranker.CANDIDATES)")
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--write", action="store_true", help="model.onnx 를 랭커 폴더에 저장 (서빙이 onnxruntime 사용)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import joblib
    import onnxruntime
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1)
    d = Path(a.model)
    meta = json.loads((d / META_FILE).read_text())
    model = joblib.load(d / MODEL_FILE)
    cols = [FEATURES.index(k) for k in meta["features"]]
    rng = np.random.default_rng(a.seed)
    X = features(model, a.n, rng)
    onnx_path = d / "model.onnx" if a.write else Path("/tmp/ranker_dfm.onnx")
    t0 = time.perf_counter()
    model.export_onnx(onnx_path)
    export_s = time.perf_counter() - t0

    model.detach_onnx()
    p_torch = model.predict_proba(X)[:, 1]
    res = {"model": str(d), "n_candidates": a.n, "reps": a.reps, "threads": 1, "seed": a.seed,
           "torch_version": torch.__version__, "onnxruntime_version": onnxruntime.__version__,
           "onnx_file_kb": round(onnx_path.stat().st_size / 1024, 1), "export_s": round(export_s, 2)}
    codes, dense = model._transform(X)                    # "네트워크만": 전처리를 뺀 순수 추론 (같은 입력)
    tc, td = torch.from_numpy(codes), torch.from_numpy(dense)

    def torch_net(_):
        with torch.no_grad():
            return model.net_(tc, td)

    with threadpool_limits(limits=1, user_api="openmp"):
        res["pytorch"] = timeit(model.predict_proba, X, a.reps)
        res["pytorch_net_only"] = timeit(torch_net, X, a.reps)
        model.attach_onnx(onnx_path)
        p_onnx = model.predict_proba(X)[:, 1]
        res["onnxruntime"] = timeit(model.predict_proba, X, a.reps)
        res["onnxruntime_net_only"] = timeit(lambda _: model._ort.run(None, {"codes": codes, "dense": dense}), X, a.reps)
        res["preprocess_only"] = timeit(model._transform, X, a.reps)
        if a.gbdt:
            g = joblib.load(Path(a.gbdt) / MODEL_FILE)
            res["gbdt_reference"] = timeit(g.predict_proba, X, a.reps)
    res["max_abs_diff"] = float(np.abs(p_onnx - p_torch).max())
    res["speedup_p50"] = round(res["pytorch"]["p50_ms"] / res["onnxruntime"]["p50_ms"], 2)
    res["speedup_net_p50"] = round(res["pytorch_net_only"]["p50_ms"] / res["onnxruntime_net_only"]["p50_ms"], 2)
    res["features"] = [FEATURES[c] for c in cols]
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
