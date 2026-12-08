"""FAISS 색인(app.services.ann): flat 색인은 정확 방식(search_core)과 같은 결과, 근사 색인은 높은 일치율."""
import numpy as np
import pytest

pytest.importorskip("faiss")

from app.services import ann, search_core  # noqa: E402


def _catalog(n_a=3000, n_b=1200, d=32, seed=0):
    rng = np.random.default_rng(seed)
    # 두 데이터셋이 임베딩 공간에서 떨어져 있게 (실제 H&M · Amazon처럼)
    ca, cb = rng.normal(size=d), rng.normal(size=d)
    text = search_core.l2(np.r_[rng.normal(size=(n_a, d)) + 2 * ca, rng.normal(size=(n_b, d)) + 2 * cb])
    image = search_core.l2(np.r_[rng.normal(size=(n_a, d)) + 2 * ca, rng.normal(size=(n_b, d)) + 2 * cb])
    image[:50] = 0                                                      # 이미지 없는 상품
    sources = np.array(["a"] * n_a + ["b"] * n_b, object)
    return sources, text, image, rng


@pytest.mark.parametrize("merge,min_rel", [("per_source_z", None), ("per_source_rank", None), ("per_source_rank", 0.7)])
def test_flat_matches_exact_search(merge, min_rel):
    sources, text, image, rng = _catalog()
    ix = ann.AnnIndex(sources, text, image, kind="flat")
    weights = {"text": 0.7, "image": 0.3}
    for _ in range(5):
        q = {"text": search_core.l2(rng.normal(size=(1, 32))), "image": search_core.l2(rng.normal(size=(1, 32)))}
        top, sc = search_core.search(q, {"text": text, "image": image}, weights, sources, 20, merge, min_rel)
        rows, sc2 = ix.search(q, weights, 20, merge, min_rel)
        # 데이터셋마다 1위 백분위가 같아(동점) 순서만 다를 수 있다 → 같은 상품 · 같은 점수인지 비교
        assert set(rows.tolist()) == set(top[0].tolist())
        np.testing.assert_allclose(np.sort(sc2), np.sort(sc[0]), atol=1e-3)


def test_min_rel_demotes_unrelated_source():
    sources, text, image, rng = _catalog()
    ix = ann.AnnIndex(sources, text, image, kind="flat")
    q = {"text": text[10:11]}                                          # 데이터셋 a 상품 그대로 → b는 후순위
    rows, sc = ix.search(q, {"text": 1.0}, 20, "per_source_rank", 0.9)
    assert (sources[rows] == "a").all()


def test_hnsw_and_ivfpq_recall():
    sources, text, image, rng = _catalog(n_a=8000, n_b=6000)
    weights = {"text": 0.5, "image": 0.5}
    # 무작위 가우시안은 근사 색인에 최악 조건 — 하한만 확인. 실제 카탈로그 일치율 · 지연은 recsys/ann_bench.py
    for kind, floor in (("hnsw", 0.8), ("ivfpq", 0.6)):
        ix = ann.AnnIndex(sources, text, image, kind=kind)
        hit = 0
        for _ in range(20):
            q = {"text": search_core.l2(rng.normal(size=(1, 32))), "image": search_core.l2(rng.normal(size=(1, 32)))}
            top, _ = search_core.search(q, {"text": text, "image": image}, weights, sources, 10, "per_source_z")
            rows, _ = ix.search(q, weights, 10, "per_source_z")
            hit += len(set(rows.tolist()) & set(top[0].tolist()))
        assert hit / 200 >= floor, (kind, hit / 200)


def test_stage1_candidates_match_rule_score():
    sources, text, image, rng = _catalog()
    pop = {"a": rng.normal(size=3000), "b": rng.normal(size=1200)}
    ix = ann.AnnIndex(sources, text, image, kind="flat", pop=pop)
    u_t, u_i, gamma = search_core.l2(rng.normal(size=32)), search_core.l2(rng.normal(size=32)), 0.3
    m = sources == "a"
    z = lambda s: (s - s.mean()) / (s.std() + 1e-6)                   # noqa: E731
    rule = z(text[m] @ u_t) + z(image[m] @ u_i) + gamma * pop["a"]
    want = np.argsort(-rule)[:300]
    rows, score = ix.candidates("a", u_t, u_i, gamma, 300)
    assert rows.tolist() == np.flatnonzero(m)[want].tolist()
    np.testing.assert_allclose(score, rule[want], atol=1e-3)


def test_get_caches_per_catalog_index():
    sources, text, image, _ = _catalog()
    ix = type("Ix", (), {"sources": sources, "text": text, "image": image, "__len__": lambda self: len(sources)})()
    assert ann.get(ix, "flat", wait=True) is None                     # 작은 카탈로그는 정확 방식
    a = ann.get(ix, "flat", wait=True, min_items=0)
    assert a is not None and ann.get(ix, "flat", min_items=0) is a
    assert ann.get(ix, "nope", min_items=0) is None
