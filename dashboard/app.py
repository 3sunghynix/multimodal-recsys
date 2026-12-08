"""Streamlit admin console: evaluation and simulator reports (read-only) and confirmed model swap."""
from datetime import datetime, timezone
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import altair as alt
import pandas as pd
import streamlit as st

from dashboard.data import (KNOWN_METRICS, SNAPSHOTS, activate_model, candidate_comparison, confidence_interval, delta,
                            get_api, get_experiment_stats, get_metrics_timeseries, offline_report,
                            parquet_inventory, search_eval_summary, simulator_summary)


ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
API = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
# API_BASE_URL 은 대시보드 → 서버 내부망 호스트 (docker 환경에서 보통 http://api:8000).
# HOST_API_URL 은 시뮬레이터 CLI 를 **사용자 터미널에서** 돌릴 때 쓸 주소 — 기본은 compose 표준 포트 8000.
# 로컬 포트가 8001 로 매핑돼 있으면 (docker-compose.override.yml 참고) HOST_API_URL=http://localhost:8001.
HOST_API_URL = os.getenv("HOST_API_URL", "http://localhost:8000")
RESULTS = Path(os.getenv("OFFLINE_RESULTS_DIR", str(ROOT / "results/ume")))
RUNS = Path(os.getenv("SIM_RUNS_DIR", str(ROOT / "simulator/runs")))
# 검색 평가 결과 (backend/scripts/search_baseline_eval.py --out /data/search_eval.json). compose는 ./data 를 /data 로 붙인다.
SEARCH_EVAL = Path(os.getenv("SEARCH_EVAL_PATH", "/data/search_eval.json" if Path("/data").is_dir() else str(ROOT / "data/search_eval.json")))
DATA = Path(os.getenv("DEV_DATA_DIR", str(ROOT / "data/dev_subset")))
PAGES = ["A/B 테스트", "시뮬레이터", "모니터링 페이지"]
LABELS = {"map@12": "MAP@12", "ndcg@12": "NDCG@12", "recall@12": "Recall@12", "recall@300": "Recall@300",
          "coverage@12": "Coverage@12", "brand_alignment@12": "브랜드 일치도@12", "intra_list_diversity@12": "목록 내 다양성@12",
          "hitrate@50": "HitRate@50", "ndcg@50": "NDCG@50", "mrr@10": "MRR@10"}
PERSONAS = {"trendsetter":"트렌드세터", "practical":"실용주의자", "value_seeker":"가성비추구",
            "brand_loyal":"브랜드충성", "impulse_buyer":"충동구매", "careful_explorer":"신중탐색", "window_shopper":"눈팅형",
            "price_sensitive":"이전 버전 · 가격 민감형", "explorer":"이전 버전 · 탐색형", "repeat_purchaser":"이전 버전 · 재구매형"}


def read_small(path):
    with path.open("rb") as f:
        return f.read(8 * 1024 * 1024 + 1)


def choose_offline():
    default = HERE / "data/reported_offline.json"
    files = sorted(RESULTS.glob("*.json")) if RESULTS.is_dir() else []
    labels = {"원본 결과 자동 선택 · 없으면 문서 보고값": None}
    labels.update({f"로컬 결과 · {p.name}": p for p in files})
    labels["문서 보고값 · PR #23"] = default
    label = st.selectbox("결과 파일", list(labels), key="offline_file")
    uploaded = st.file_uploader("평가 JSON 가져오기", type=["json"], key="offline_upload",
                                help="recsys.ume 또는 recsys.run_eval의 결과. 서로 다른 파일의 고객 집합을 임의로 합치지 않습니다.")
    try:
        if uploaded:
            report = offline_report(uploaded.getvalue(), uploaded.name)
        elif labels[label] is None:
            source_name = st.selectbox("데이터셋", ["hm", "amazon"],
                                      format_func=lambda s: "H&M" if s == "hm" else "Amazon", key="dataset")
            path = RESULTS / f"{source_name}_test_pca.json"
            if path.is_file():
                report = offline_report(read_small(path), path.name)
                if report["reported"] or len(report["sources"]) != 1 or report["sources"][0]["source"] != source_name or report["sources"][0]["split"] != "test":
                    raise ValueError("자동 선택 파일의 source/test 조건이 일치하지 않습니다.")
            else:
                st.caption(f"{path.name} 미설치 → 문서 보고값 사용. 원본 JSON을 results/ume/에 넣으면 다음 화면 갱신부터 우선 표시합니다.")
                report = offline_report(read_small(default), "문서 보고값 · PR #23")
            return report, next(s for s in report["sources"] if s["source"] == source_name)
        else:
            report = offline_report(read_small(labels[label]), label)
        sources = sorted({s["source"] for s in report["sources"]}, key=lambda s: (s != "hm", s))
        source_name = st.selectbox("데이터셋", sources, format_func=lambda s: "H&M" if s == "hm" else "Amazon", key="dataset")
        candidates = [s for s in report["sources"] if s["source"] == source_name]
        if len(candidates) != 1:
            raise ValueError("같은 source의 평가가 중복되었습니다. 한 평가 집합만 제공하세요.")
        return report, candidates[0]
    except (OSError, ValueError, KeyError, TypeError) as error:
        st.error(f"평가 파일 확인 필요: {error}")
        st.stop()


def sidebar():
    with st.sidebar:
        st.markdown("### MSRS<span style='color:#e34b48'>.</span>", unsafe_allow_html=True)
        st.caption("ADMIN CONSOLE / LOCAL")
        page = st.radio("관리 메뉴", PAGES, index=0, label_visibility="collapsed", key="page")
        st.divider()
        st.caption("v0.2 · 모델 교체 외 읽기 전용")
        st.caption("합성 실험·저장 결과를 구분합니다. 서버 변경은 모니터링 페이지의 확인된 모델 교체뿐입니다.")
    return page


def report_banner(report, source):
    if report["reported"]:
        st.warning("문서 보고값 · 반올림 수치 / 실시간 결과가 아닙니다.")
    else:
        st.info("평가 파일에서 읽은 기록값입니다. 이번 화면에서 모델을 재평가하지 않습니다.")
    n = source.get("eval", {}).get("users")
    st.caption(f"{source['source'].upper()} · {source['split']} · 평가 고객 {int(n):,}명" if n is not None else f"{source['source']} · {source['split']} · 평가 고객 수 미제공")


def lab():
    st.subheader("검색·추천 오프라인 평가")
    st.caption("같은 평가 집합에서 모델을 비교하고, 정확도와 노출 범위의 차이를 확인합니다.")
    with st.expander("결과 파일과 데이터셋 선택", expanded=True):
        report, source = choose_offline()
    report_banner(report, source)
    names = list(source["models"])
    service_name = "ume+popscore2.0" if source["source"] == "hm" else "ume+popscore2.0+brand2.0"
    if service_name in names:
        names = [n for n in ("popularity", service_name) if n in names] + [n for n in names if n not in {"popularity", service_name}]
    selected = st.multiselect("비교 모델 · 최대 4개", names, default=names[:4], max_selections=4, key="models")
    if not selected:
        st.info("비교할 모델을 하나 이상 선택하세요.")
        return
    candidate = next((n for n in selected if n != "popularity"), selected[0])
    st.subheader("주요 지표")
    st.caption(f"카드 표시: {candidate} / 차이는 같은 파일의 popularity 대비 절대 차이입니다.")
    card_metrics = ["map@12", "recall@300", "coverage@12"]
    if source["source"] == "amazon":
        card_metrics.append("brand_alignment@12")
    columns = st.columns(len(card_metrics))
    for column, metric in zip(columns, card_metrics):
        value = source["models"][candidate].get(metric)
        change = delta(source, candidate, metric)
        with column:
            display = "미제공" if value is None else (f"{value:.1%}" if metric == "brand_alignment@12" else f"{value:.4f}")
            difference = None
            if change and candidate != "popularity":
                difference = f"{change['difference'] * 100:+.2f}%p" if metric == "brand_alignment@12" else f"{change['difference']:+.4f}"
            st.metric(LABELS[metric], display,
                      delta=difference,
                      delta_color="off", border=True)
    st.caption("Coverage 증가는 노출 범위 확대이며 항상 성능 개선을 뜻하지 않습니다. 브랜드 일치도는 고객별 최다 브랜드 비중과 다릅니다.")
    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("모델별 지표 비교")
        available = [m for m in KNOWN_METRICS if any(m in source["models"][n] for n in selected)]
        metric = st.selectbox("차트 지표", available, format_func=lambda m: LABELS[m], key="chart_metric")
        rows = [{"모델": n, "값": source["models"][n].get(metric)} for n in selected if source["models"][n].get(metric) is not None]
        chart = alt.Chart(pd.DataFrame(rows)).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
            x=alt.X("모델:N", sort=selected, axis=alt.Axis(labelAngle=-15)), y=alt.Y("값:Q", title=LABELS[metric]),
            color=alt.Color("모델:N", scale=alt.Scale(scheme="tableau10"), legend=None), tooltip=["모델", alt.Tooltip("값:Q", format=".5f")]).properties(height=270)
        st.altair_chart(chart, use_container_width=True)
    with right:
        st.subheader("비교 해석")
        change = delta(source, candidate, metric)
        if change:
            st.write(f"{candidate}의 {LABELS[metric]} 차이: **{change['difference']:+.5f}**")
            st.write("상대 변화: 계산 불가(기준값 0)" if change["relative"] is None else f"상대 변화: **{change['relative']:+.1%}**")
        else:
            st.info("같은 평가 파일에 popularity 기준값이 없어 개선율을 계산하지 않습니다.")
        try:
            ci = confidence_interval(source, candidate, metric)
            st.write(f"파일 제공 차이의 95% 구간: [{ci[0]:+.5f}, {ci[1]:+.5f}]" if ci else "95% 구간: 파일에 미제공")
        except ValueError as error:
            st.error(str(error))
        st.caption("서로 다른 데이터셋·분할·고객 집합·K의 지표를 같은 실험으로 합치지 않습니다. 문서 반올림값의 변화율은 근사값입니다.")
        st.button("이 모델로 교체 · 모니터링 페이지에서", disabled=True, help="평가 파일의 모델명은 서버 모델 버전과 다릅니다. 교체는 모니터링 페이지 › 모델 버전 · 재학습 후보에서 합니다.")
    st.subheader("상세 결과")
    table = pd.DataFrame([{ "모델": n, **{LABELS[m]: source["models"][n].get(m) for m in available}} for n in selected])
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button("표 CSV 다운로드", table.to_csv(index=False).encode("utf-8-sig"), "model_comparison.csv", "text/csv")
    with st.expander("출처·조건·미연결 지표"):
        if report["provenance"]:
            st.json(report["provenance"])
        for note in report["notes"]:
            st.write(f"• {note}")
        st.write("학교 과제용 HitRate@50·NDCG@50·검색 MRR@10 등은 해당 결과 파일이 준비된 뒤 표시합니다. Recall을 HitRate로 대체하지 않습니다.")


def simulator():
    st.title("시뮬레이터 결과")
    st.warning("로컬 합성 행동 결과입니다. 서버 A/B 실험·실제 고객 CTR이 아닙니다.")
    files = sorted(RUNS.glob("*/summary.json")) if RUNS.is_dir() else []
    chosen = st.selectbox("로컬 실행 결과", files, format_func=lambda p: p.parent.name) if files else None
    upload = st.file_uploader("summary.json 가져오기", type=["json"], key="sim_upload")
    if not upload and chosen is None:
        st.info("아직 결과가 없습니다. simulator/runs/<실행명>/summary.json을 연결하거나 업로드하세요.")
        return
    try:
        report = simulator_summary(upload.getvalue() if upload else read_small(chosen))
    except (ValueError, OSError, KeyError, TypeError) as error:
        st.error(f"시뮬레이터 파일 확인 필요: {error}")
        return
    x, y, z = st.columns(3)
    x.metric("생성 고객", f"{report['generated_customers']:,}", border=True)
    y.metric("생성 제외", f"{len(report['skipped_customers']):,}", border=True)
    z.metric("서버 이벤트 전송", "없음 · 로컬 재생", border=True)
    personas = sorted({g["persona"] for g in report["groups"]})
    if not personas:
        st.info("표시할 모델 그룹이 없습니다.")
        return
    persona = st.selectbox("페르소나 · 같은 유형 안에서 모델 비교", personas, format_func=lambda p: PERSONAS.get(p, p))
    if persona == "brand_loyal":
        st.info("브랜드 충성형은 강한 브랜드 선호의 스트레스 테스트이며 실제 고객 분포를 재현하지 않습니다.")
    rows = [g for g in report["groups"] if g["persona"] == persona]
    table = pd.DataFrame([{ "모델": r["model"], "모델 버전 ID": r.get("model_version_id"), "실험 ID": r.get("experiment_id"), "그룹": r.get("variant"),
                            "고객": r["customers"], "노출": r["views"], "클릭": r["clicks"], "장바구니": r["carts"], "구매": r["purchases"], "CTR": r["ctr"] } for r in rows])
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("CTR = 클릭 / 노출. 노출이 없으면 계산 불가입니다. 페르소나 사이 CTR 크기를 모델 우열로 해석하지 않습니다.")
    if len({r["model"] for r in rows}) == 1:
        st.info("현재 한 모델의 결과만 있습니다. UME 대비 개선율이나 A/B 유의성을 표시하지 않습니다.")
    with st.expander("제외 사유·시뮬레이터 한계"):
        counts = pd.Series([s.get("reason", "unknown") for s in report["skipped_customers"]]).value_counts()
        st.dataframe(counts.rename_axis("제외 사유").reset_index(name="고객 수"), hide_index=True)
        for note in report.get("notes", []):
            st.write(note)
    with st.expander("시뮬레이터 서버 실행 (CLI)", expanded=False):
        st.caption("`simulator/server_run.py` (A1) 는 실제 서버 API 로 고객 · 세션 · 이벤트 전부 보냅니다. "
                    "대시보드에서 직접 실행하지 않고 **아래 명령을 복사해 터미널에서 실행**하세요.")
        c_customers, c_sessions, c_k = st.columns(3)
        n_customers = c_customers.number_input("고객 수", min_value=1, max_value=100000, value=100, step=1)
        n_sessions = c_sessions.number_input("세션/고객", min_value=1, max_value=50, value=3, step=1)
        n_k = c_k.number_input("세션당 추천 수", min_value=1, max_value=100, value=10, step=1)
        run_id = st.text_input("run-id (멱등 네임스페이스)", value=f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}")
        # 대시보드는 docker 네트워크 내부 호스트명 (보통 http://api:8000) 을 쓰지만 CLI 는 호스트 터미널에서
        # 돌리므로 HOST_API_URL 주소를 쓴다 (기본 http://localhost:8000, PR #73 리뷰).
        cmd = (f"python -m simulator.server_run --base-url {HOST_API_URL} "
                f"--customers {int(n_customers)} --sessions {int(n_sessions)} --k {int(n_k)} "
                f"--click-rate 0.10 --purchase-rate 0.02 --run-id {run_id} "
                f"--out simulator/runs/{run_id}")
        st.code(cmd, language="bash")
        st.caption(f"예상 추천 호출: **{int(n_customers) * int(n_sessions):,}** 번. 재실행하려면 run-id 를 바꿔야 멱등 충돌이 없습니다. "
                    f"대시보드 컨테이너가 쓰는 주소(`{API}`) 는 docker 네트워크 내부라 호스트 터미널에서는 안 됩니다. "
                    f"포트가 8001 로 매핑돼 있으면 `HOST_API_URL=http://localhost:8001` 로 대시보드를 켜세요. "
                    f"compose 네트워크 안에서 돌리고 싶으면 api 이미지에 simulator/ 가 없으므로 볼륨 마운트가 필요합니다: "
                    f"`docker compose run --rm -v ./simulator:/app/simulator api python -m simulator.server_run --base-url http://api:8000 ...`.")


def mab_section(pilot):
    """C 그룹 (UME + MAB 탐색 슬롯) 결과. catalog_pilot --arms ABC 요약에만 있다."""
    st.markdown("**C · UME + MAB 탐색 슬롯**")
    labels = {"B_vs_A": "B(UME) − A(인기)", "C_vs_B": "C(UME+탐색) − B(UME)", "C_vs_A": "C(UME+탐색) − A(인기)"}
    rows = []
    for key, c in pilot.get("comparisons", {}).items():
        if c is None:
            continue
        rows.append({"비교": labels.get(key, key), "대조 클릭률": c["A"]["rate"], "실험 클릭률": c["B"]["rate"],
                     "차이": c["difference_B_minus_A"], "95% 구간": f"[{c['ci95'][0]:+.2%}, {c['ci95'][1]:+.2%}]",
                     "p-value": c["p_value"]})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    m = pilot["mab"]
    ctr = lambda v: "—" if v is None else f"{v:.2%}"                                     # noqa: E731
    st.write(f"탐색 슬롯 {m['exploration_slots']:,}개 (서로 다른 상품 {m['distinct_exploration_items']:,}) · "
             f"탐색 CTR {ctr(m['exploration_ctr'])} vs C 그룹 일반 슬롯 CTR {ctr(m['exploit_ctr_in_c'])}")
    st.write(f"신규 상품: 탐색 슬롯 {m['new_item_slots']:,}회 · 노출된 신규 상품 {m['new_items_shown']:,}개 "
             f"(지정 {pilot.get('new_items', 0):,}개, 다른 그룹에서 노출 {m['new_items_shown_in_other_arms']:,}개)")
    batches = pilot.get("batches")
    if isinstance(batches, list) and len(batches) > 1:
        df = pd.DataFrame(batches).set_index("batch")[["exploration_ctr", "c_ctr"]]
        st.line_chart(df.rename(columns={"exploration_ctr": "탐색 슬롯 CTR", "c_ctr": "C 그룹 전체 CTR"}))
        st.caption("배치마다 앞 배치의 노출 · 클릭이 탐색 선택(UCB)에 반영됩니다. 모의 행동이며 실제 사용자 반응 추정이 아닙니다.")


def server_ab_section():
    """서버에서 집계한 실시간 A/B 통계 (A5). 변량별 노출 · 클릭 · CTR + Wilson CI, 두 비율 Z-test (명세 4.5)."""
    st.caption("서버가 실 로그에서 계산한 A/B 통계입니다. 파일럿(아래 탭)과 달리 실제 사용자 · 시뮬레이터 행동이 전부 반영됩니다.")
    try:
        experiments = get_api(API, "/experiments")
    except ValueError as error:
        st.info(f"서버 API 미연결. ({error})")
        return
    if not experiments:
        st.info("아직 등록된 실험이 없습니다. `POST /experiments` 로 실험을 만든 뒤 시뮬레이터/쇼핑 화면 로그가 쌓이면 여기 표시됩니다.")
        return
    # 진행 중 실험이 있으면 그걸 기본 선택 (PR #73 리뷰 — 기존 index 는 양쪽 모두 0 이라 의미 없었음).
    default_idx = next((i for i, e in enumerate(experiments) if e.get("status") == "running"), 0)
    chosen = st.selectbox("실험 선택", experiments, index=default_idx,
                          format_func=lambda e: f"{e['id']} · {e['name']} ({e['status']})")
    try:
        stats = get_experiment_stats(API, int(chosen["id"]))
    except ValueError as error:
        st.error(str(error))
        return
    variants = stats.get("variants") or []
    if not variants:
        st.info("아직 집계할 노출 · 클릭이 없습니다 (is_setup=True 는 제외).")
        return
    table = pd.DataFrame([{
        "그룹": v["variant"], "참여 고객": v["users"], "노출": v["impressions"], "클릭": v["clicks"], "구매": v["purchases"],
        "CTR": v["ctr"], "CTR 95% CI": f"[{v['ctr_ci_95'][0]:.2%}, {v['ctr_ci_95'][1]:.2%}]",
    } for v in variants])
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"CTR": st.column_config.NumberColumn(format="percent")})
    comps = stats.get("comparisons") or []
    if comps:
        st.markdown("**그룹 간 비교** · 두 비율 Z-test")
        comp_table = pd.DataFrame([{
            "지표": c["metric"].upper(), "기준": c["baseline"], "실험": c["treatment"],
            "기준률": c["baseline_rate"], "실험률": c["treatment_rate"], "차이": c["diff"],
            "lift": c.get("lift"), "차이 95% CI": f"[{c['diff_ci_95'][0]:+.2%}, {c['diff_ci_95'][1]:+.2%}]",
            "p-value": c["p_value"], "유의": "✅" if c.get("significant") else "—",
        } for c in comps])
        st.dataframe(comp_table, hide_index=True, width="stretch",
                     column_config={"기준률": st.column_config.NumberColumn(format="percent"),
                                     "실험률": st.column_config.NumberColumn(format="percent"),
                                     "차이": st.column_config.NumberColumn(format="%+.4f"),
                                     "lift": st.column_config.NumberColumn(format="percent"),
                                     "p-value": st.column_config.NumberColumn(format="%.4f")})
        st.caption("유의 기준 p<0.05. 노출 0인 그룹은 비교에서 제외됩니다. is_setup=True 이벤트는 집계에 포함되지 않습니다.")
    else:
        st.caption("비교할 변량 쌍이 없거나 노출 0입니다.")
    analysis_block(stats.get("analysis"))


DECISION_LABEL = {
    "treatment_wins": "✅ 실험 그룹 우세 (주 지표 유의, 가드레일 통과)",
    "treatment_loses": "⛔ 실험 그룹 열세 (주 지표 유의하게 낮음)",
    "no_significant_difference": "➖ 유의한 차이 없음 (표본 충분)",
    "underpowered": "⏳ 표본 부족 — 판정 보류",
    "guardrail_fail": "⚠️ 가드레일 실패 — 채택 보류",
    "invalid_srm": "🚫 배정 비율 불일치(SRM) — 결과 해석 불가",
}


def analysis_block(a):
    """B3 분석 계획: 고객 단위 주 지표 · 가드레일 · 표본 수 · 판정 (서버 /stats 의 analysis)."""
    if not a or a.get("status") != "ok":
        return
    st.markdown("**판정 (B3 분석 계획)** · 배정 단위 = 고객")
    st.subheader(DECISION_LABEL.get(a["decision"], a["decision"]))
    pct = st.column_config.NumberColumn(format="percent")
    rows = [{"구분": "주 지표", "지표": c["metric"], "실험": c["treatment"], "기준률": c["baseline_rate"], "실험률": c["treatment_rate"],
             "차이 95% CI": _ci(c["diff_ci_95"]), "p": c["p_value"], "p (Holm)": c.get("p_value_holm"), "p (BH)": None}
            for c in a["primary"]]
    rows += [{"구분": "보조", "지표": c["metric"], "실험": c["treatment"], "기준률": c["baseline_rate"], "실험률": c["treatment_rate"],
              "차이 95% CI": _ci(c["diff_ci_95"]), "p": c["p_value"], "p (Holm)": c.get("p_value_holm"), "p (BH)": c.get("p_value_bh")}
             for c in a["secondary"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"기준률": pct, "실험률": pct, "p": st.column_config.NumberColumn(format="%.4f"),
                                "p (Holm)": st.column_config.NumberColumn(format="%.4f"),
                                "p (BH)": st.column_config.NumberColumn(format="%.4f")})
    ctr = next((c for c in a["secondary"] if c["metric"] == "ctr" and c.get("design_effect")), None)
    if ctr:
        st.caption(f"CTR design effect {ctr['design_effect']:.1f} — 노출을 독립으로 본 Z-test(위 표)는 분산을 이만큼 과소평가합니다.")
    g = pd.DataFrame([{"가드레일": x["name"], "실험": x.get("treatment", "전체"), "규칙": x["rule"],
                       "값": x.get("value"), "통과": {True: "✅", False: "❌", None: "—"}[x["ok"]]} for x in a["guardrails"]])
    st.dataframe(g, hide_index=True, width="stretch")
    plan = a["sample_size"]
    need, cur = plan.get("required_baseline_users"), plan.get("current_users")
    mde = plan.get("current_mde_absolute")
    st.caption(f"표본 수: 주 지표 기준률 {plan['baseline_rate']:.1%}에서 상대 {plan['mde_relative']:.0%} 차이를 "
               f"검정력 {plan['power_target']:.0%}로 검출하려면 그룹당 약 {need:,}명 필요 · 현재 {cur[0]:,} / {cur[1]:,}명"
               + (f" · 현재 검출 가능한 최소 차이 {mde:+.2%}p" if mde else "") if need else "표본 수: 기준률이 0 또는 1이라 계산 불가")


def _ci(ci):
    lo, hi = ci
    return "계산 불가" if lo is None or hi is None else f"[{lo:+.2%}, {hi:+.2%}]"


def ab_page():
    st.title("A/B 테스트")
    offline_tab, server_tab, simulated_tab, search_tab = st.tabs(
        ["추천 평가", "서버 A/B (라이브)", "A/B 시뮬레이션", "검색 품질"])
    with offline_tab:
        lab()
    with server_tab:
        server_ab_section()
    with simulated_tab:
        st.caption("첫 세션에서 한 번 이상 클릭한 고객 비율의 Z-test입니다. 전체 세션 CTR은 별도로 표시하며 검정에 사용하지 않습니다.")
        from dashboard.data import load_json
        pilot_files = sorted(RUNS.glob("*/catalog_ab_summary.json")) if RUNS.is_dir() else []
        if pilot_files:
            path = st.selectbox("실제 카탈로그 파일럿", pilot_files, format_func=lambda p: p.parent.name)
            try:
                pilot = load_json(read_small(path))
                if pilot["kind"] != "real_catalog_ab_pilot":
                    raise ValueError("실제 카탈로그 파일럿 요약이 필요합니다.")
                result = pilot["comparison"]
                st.caption("실제 상품과 추천 모델을 사용한 모의 고객 실험입니다.")
                st.bar_chart(pd.DataFrame({
                    "그룹": ["A · Popularity", "B · UME"],
                    "첫 세션 고객 클릭률": [result[arm]["rate"] for arm in "AB"],
                }).set_index("그룹"))
                lo, hi = result["ci95"]
                p = result["p_value"]
                st.write(f"B − A의 95% 신뢰구간: [{lo:+.2%}, {hi:+.2%}]")
                st.write(f"p-value: {p:.4g}" if p is not None else "p-value: 표본 또는 기대 빈도 부족")
                st.dataframe(pd.DataFrame([
                    {"그룹": arm, "고객": result[arm]["customers"],
                     "전체 CTR": pilot["groups"][arm].get("click", 0) / pilot["groups"][arm]["view"]}
                    for arm in "AB"
                ]), hide_index=True)
                st.write(f"UME 인기 모델 대체: {pilot['ume_fallback_count']} / {pilot['ume_requests']}"
                         f" · 이력 0개 신규 고객 (두 그룹 합계): {pilot.get('cold_start_customers', '—')}명")
                if "distinct_recommended_items" in pilot:
                    d = pilot["distinct_recommended_items"]
                    st.write(f"추천된 서로 다른 상품 수: A {d['A']:,} · B {d['B']:,}")
                if "elapsed_seconds" in pilot:
                    st.caption(f"실행 시간 {pilot['elapsed_seconds']:,.0f}초 (고객당 {pilot['seconds_per_customer']}초)")
                rows = []
                for persona, item in pilot.get("by_persona", {}).items():
                    c = item["comparison"]
                    if c is None:
                        continue
                    rows.append({"페르소나": PERSONAS.get(persona, persona),
                                 "고객 A/B": f"{c['A']['customers']}/{c['B']['customers']}",
                                 "A 클릭률": c["A"]["rate"], "B 클릭률": c["B"]["rate"],
                                 "B − A": c["difference_B_minus_A"],
                                 "95% 구간": f"[{c['ci95'][0]:+.2%}, {c['ci95'][1]:+.2%}]",
                                 "p-value": c["p_value"],
                                 "신규 고객": item["cold_start_customers"],
                                 "UME 대체": item["ume_fallback_count"]})
                if rows:
                    st.markdown("**페르소나별**")
                    st.dataframe(pd.DataFrame(rows), hide_index=True)
                    st.caption("페르소나별 검정은 다중 비교 미보정입니다. 표본 부족이면 p-value가 비어 있습니다. 자동 승자는 선택하지 않습니다.")
                if "mab" in pilot:
                    mab_section(pilot)
            except (ValueError, KeyError, TypeError, OSError) as error:
                st.error(str(error))
        else:
            st.caption("합성 · 임시 결과 (실제 카탈로그 A/B로 교체 예정). 현재 가상 상품으로 만든 인기 vs 카테고리 인기 비교이며, 최종 목표는 실제 카탈로그와 추천 API를 사용한 UME vs 인기 비교입니다.")
            files = sorted(RUNS.glob("*/scale_summary.json")) if RUNS.is_dir() else []
            chosen = st.selectbox("규모·A/B 실행 결과", files, format_func=lambda p:p.parent.name, key="ab_file") if files else None
            upload = st.file_uploader("scale_summary.json", type=["json"], key="ab_upload")
            if upload or chosen:
                try:
                    from dashboard.data import load_json
                    obj=load_json(upload.getvalue() if upload else read_small(chosen))
                    if obj.get("kind")!="synthetic_scale_fixture": raise ValueError("규모 실험 결과 파일이 필요합니다.")
                    persona=st.selectbox("검정 페르소나", list(obj['ab_by_persona']),format_func=lambda p:PERSONAS.get(p,p))
                    result=obj['ab_by_persona'][persona]
                    if result.get('metric')!='first_session_customer_click_rate':
                        raise ValueError('첫 세션 클릭률로 생성한 A/B 결과가 필요합니다. 이전 scale_summary.json을 다시 생성하세요.')
                    st.json(result)
                    st.bar_chart(pd.DataFrame({"그룹":["A","B"],"첫 세션 고객 클릭률":[result['A']['rate'],result['B']['rate']]}).set_index('그룹'))
                    groups={r['variant']:r for r in obj.get('groups',[]) if r.get('persona')==persona}
                    if all(v in groups for v in ('A','B')):
                        st.dataframe(pd.DataFrame([{'그룹':v,'전체 세션 클릭':groups[v]['clicks'],
                                                    '전체 세션 노출':groups[v]['views'],
                                                    '전체 세션 CTR':groups[v]['clicks']/groups[v]['views'] if groups[v]['views'] else None}
                                                   for v in ('A','B')]),hide_index=True)
                    st.caption("CTR = 전체 세션 클릭 / 전체 세션 노출. 페르소나별 검정은 다중 비교 미보정입니다. 자동 승자는 선택하지 않습니다.")
                except (ValueError, KeyError, TypeError, OSError) as error:st.error(str(error))
            else: st.info("아직 A/B 시뮬레이션 결과가 없습니다. python -m simulator.scale 실행 후 연결하세요.")
    with search_tab:
        search_section()


def search_section():
    """검색 품질: 서비스 검색 vs BM25 기준선 (명세 4-2 MRR ≥ 0.55 · NDCG@10 ≥ 0.50, 4-8 베이스라인)."""
    raw, label = None, None
    upload = st.file_uploader("다른 검색 평가 JSON (선택)", type=["json"], key="search_quality")
    if upload:
        raw, label = upload.getvalue(), upload.name
    elif SEARCH_EVAL.is_file():
        raw, label = read_small(SEARCH_EVAL), str(SEARCH_EVAL)
    if raw is None:
        st.info("검색 평가 파일 미연결 · 수치를 임의로 채우지 않습니다. 실행: "
                "`docker compose exec api python -m scripts.search_baseline_eval --latency --out /data/search_eval.json`")
        return
    try:
        ev = search_eval_summary(raw)
    except (ValueError, KeyError, TypeError) as error:
        st.error(f"검색 평가 파일 확인 필요: {error}")
        return
    st.caption(f"{label} · {ev['split']} · 질의 {ev['n_queries']}개 · 상위 {ev.get('k', 10)}개 · {ev['evaluation_id']}")
    systems, targets = ev["systems"], ev["targets"]
    main_name = "service" if "service" in systems else "bm25"
    cols = st.columns(3)
    for col, m in zip(cols, ("mrr@10", "ndcg@10", "p@10")):
        v = systems[main_name][m]
        base = systems["bm25"][m] if main_name == "service" else None
        target = targets.get(m)
        with col:
            st.metric(m.upper() + (" · 서비스" if main_name == "service" else " · BM25"), f"{v:.3f}",
                      delta=None if base is None else f"{v - base:+.3f} vs BM25", delta_color="off", border=True,
                      help=None if target is None else f"명세 목표 ≥ {target:.2f} · {'충족' if v >= target else '미달'}")
    if targets and main_name == "service":
        st.write(" · ".join(f"{m.upper()} ≥ {t:.2f}: **{'충족' if systems['service'][m] >= t else '미달'}**"
                            for m, t in targets.items()))
    chart = alt.Chart(pd.DataFrame(ev["rows"])).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("지표:N", title=None), xOffset="시스템:N", y=alt.Y("값:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("시스템:N", scale=alt.Scale(scheme="tableau10")), tooltip=["시스템", "지표", alt.Tooltip("값:Q", format=".4f")])
    rules = alt.Chart(pd.DataFrame([{"지표": m.upper(), "목표": t} for m, t in targets.items()])).mark_tick(
        color="#d62728", thickness=2, size=40).encode(x="지표:N", y="목표:Q", tooltip=["지표", "목표"]) if targets else None
    st.altair_chart((chart + rules if rules is not None else chart).properties(height=280), use_container_width=True)
    if targets:
        st.caption("빨간 눈금 = 명세 목표값")
    if ev["diffs"]:
        st.dataframe(pd.DataFrame([{"지표": m.upper(), "서비스 − BM25": d["diff"],
                                    "95% 구간": f"[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]",
                                    "유의": "예" if d["ci95"][0] > 0 or d["ci95"][1] < 0 else "아니오"}
                                   for m, d in ev["diffs"].items()]), hide_index=True, width="stretch")
        st.caption("질의 단위 짝지은 부트스트랩 (10,000회, seed 42).")
    if ev["latency"]:
        L = ev["latency"]
        a, b = st.columns(2)
        a.metric("검색 지연 p95 · 서버", f"{L['server_p95_ms']:.0f}ms", delta=f"목표 {L['target_p95_ms']:.0f}ms",
                 delta_color="off", border=True)
        b.metric("검색 지연 p95 · 왕복", f"{L['client_p95_ms']:.0f}ms", border=True)
        st.caption(f"측정: warm-up {L.get('warmup', '?')}회 → {L.get('calls', '?')}회 단건 · 색인 {L.get('index_used', {})}")
    st.warning("정답 판정: " + ev["relevance"])
    with st.expander("질의별 결과"):
        st.dataframe(pd.DataFrame([{"질의": r["query"], "번역": r.get("query_en"),
                                    **{f"{n} {m}": r[n][m] for n in ("service", "bm25") if n in r for m in ("mrr@10", "ndcg@10")}}
                                   for r in ev.get("per_query", [])]), hide_index=True, width="stretch")


@st.cache_data(ttl=60, show_spinner=False)
def _cached_metrics_timeseries(base_url: str, hours: int, model_version_id: int | None) -> list[dict]:
    """/metrics/window 는 bucket 당 1회 호출이라 기간 48 이면 48회. 화면 조작 때마다 다시 치지 않도록
    60 초 캐시 (PR #73 리뷰). base_url · hours · model_version_id 가 캐시 키."""
    return get_metrics_timeseries(base_url, hours=hours, step_hours=1, model_version_id=model_version_id)


def server_metrics_timeseries_section():
    """지난 N 시간 /metrics/window 를 1시간 단위로 호출 → 서버 집계 CTR 추이 (A5).
    사용자 노출 (request_id 있는 view) 기준이라 상세페이지 조회는 제외됨."""
    st.subheader("서버 지표 추이 (1시간 단위)")
    col_hours, col_model = st.columns([1, 2])
    hours = col_hours.selectbox("기간", [6, 12, 24, 48], index=2, key="ts_hours")
    try:
        models = get_api(API, "/models")
    except ValueError as error:
        st.info(f"서버 API 미연결 · 지표 추이를 표시하지 않습니다. ({error})")
        return
    options = [{"id": None, "label": "전체 모델"}] + [{"id": m["id"], "label": f"{m['id']} · {m['name']} {m['version']}"} for m in models]
    picked = col_model.selectbox("모델 필터", options, format_func=lambda o: o["label"], key="ts_model")
    try:
        series = _cached_metrics_timeseries(API, int(hours), picked["id"])
    except ValueError as error:
        st.info(f"지표 추이 집계 실패 · ({error})")
        return
    if not series:
        st.info("아직 집계할 노출 · 클릭이 없습니다. 쇼핑 화면 · 시뮬레이터가 이벤트를 보내야 표시됩니다.")
        return
    # 노출 0 인 bucket 은 CTR=None 그대로 유지 → Altair 가 선을 끊음 (PR #73 리뷰).
    df = pd.DataFrame([{"시작": b["start"], "노출": b["views"], "클릭": b["clicks"], "CTR": b["ctr"]} for b in series])
    k_views, k_clicks, k_avg_ctr = st.columns(3)
    total_views = int(df["노출"].sum())
    total_clicks = int(df["클릭"].sum())
    k_views.metric(f"{hours}h 총 노출", f"{total_views:,}", border=True)
    k_clicks.metric(f"{hours}h 총 클릭", f"{total_clicks:,}", border=True)
    k_avg_ctr.metric("평균 CTR", f"{total_clicks / total_views:.2%}" if total_views else "—", border=True)
    chart = alt.Chart(df).mark_line(point=True).encode(
        x=alt.X("시작:T", title="시각 (UTC)"),
        y=alt.Y("CTR:Q", title="CTR", axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("시작:T", title="시각"),
                 alt.Tooltip("노출:Q", title="노출"),
                 alt.Tooltip("클릭:Q", title="클릭"),
                 alt.Tooltip("CTR:Q", format=".2%")],
    ).properties(height=240)
    st.altair_chart(chart, use_container_width=True)
    st.caption("노출 view 는 추천 응답 `request_id` 가 있는 이벤트만 셈 (상세 페이지 조회 제외). "
                "/metrics/window 의 `metric_definition_version=user_click_through_v1` 정의와 일치. "
                "캐시 TTL 60초 — 지금 쌓은 로그가 안 보이면 잠깐 기다리거나 새로고침.")


def monitoring_page():
    st.title("모니터링 페이지")
    st.caption("닫힌 집계 구간의 CTR·HitRate, 임계값 알림, 재학습 요청과 후보 버전을 확인합니다.")
    st.info("'서버 지표 추이' 는 /metrics/window 를 실시간 집계합니다. 아래 '모델 버전 · 재학습 후보'는 서버 API에서 읽고, 확인 후 운영 모델을 교체할 수 있습니다.")
    server_metrics_timeseries_section()
    files=sorted(RUNS.glob('*/monitor_state.json')) if RUNS.is_dir() else []
    chosen=st.selectbox('모니터링 기록',files,format_func=lambda p:p.parent.name) if files else None
    upload=st.file_uploader('monitor_state.json',type=['json'],key='monitor_upload')
    if upload or chosen:
        try:
            from dashboard.data import load_json, number
            obj=load_json(upload.getvalue() if upload else read_small(chosen))
            latest=obj['latest']; values=latest['values']
            a,b=st.columns(2)
            for col,key in [(a,'ctr'),(b,'hitrate')]:
                value=values[key]
                col.metric(key.upper(), '계산 불가' if value is None else f"{number(value,key,1):.2%}")
            st.caption(f"집계 종료: {obj['last_window_end']} · 모델/source/고객집합/정의: {obj['identity']}")
            st.subheader('임계값 알림');st.dataframe(pd.DataFrame(obj.get('alerts',[])))
            st.subheader('재학습 요청·후보 버전');st.dataframe(pd.json_normalize(obj.get('jobs',[])))   # CT 기록의 데이터셋별 결과(sources.*)를 열로 펼침
            st.caption('requested = 재학습 요청 · failed = trainer 실패(재시도) · skipped = trainer가 조건 미달로 건너뜀 · rejected = 학습했지만 채택 규칙 미통과 · artifact_missing / record_failed = 후보는 등록됐을 수 있으나 파일 · 보고 확인 필요(재시도 안 함) · candidate_pending_review = 후보 등록(아래에서 확인 후 교체). 운영 교체는 자동으로 하지 않습니다.')
        except (ValueError,KeyError,TypeError,OSError) as error:st.error(str(error))
    else:st.info('아직 모니터링 집계 파일이 없습니다.')
    model_section()


def model_section():
    """서버의 모델 버전 · 재학습 후보 비교 · 운영 모델 교체 (POST /models/{id}/activate)."""
    st.subheader("모델 버전 · 재학습 후보")
    try:
        models = get_api(API, "/models")
        snapshots = get_api(API, SNAPSHOTS)
    except ValueError as error:
        st.info(f"서버 API 미연결 · 모델 버전을 표시하지 않습니다. ({error})")
        return
    active = [m for m in models if m.get("status") == "active"]
    st.caption(f"운영 중: {', '.join(f'{m['id']} · {m['name']} {m['version']}' for m in active) or '없음'}")
    st.dataframe(pd.DataFrame([{"id": m["id"], "모델": m["name"], "버전": m["version"], "상태": m["status"],
                                "재학습 기준 버전": str((m.get("params") or {}).get("warm_start_from_version_id") or "")} for m in models]),
                 hide_index=True, width="stretch")
    rows = candidate_comparison(models, snapshots)
    if rows:
        st.markdown("**재학습 후보 비교** · 같은 trainer 실행 · 같은 평가 고객(leave-last-out)에서 잰 기준 · 후보 지표")
        table = pd.DataFrame(rows).drop(columns=["후보 id"])
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={"기준값": st.column_config.NumberColumn(format="%.4f"),
                                    "후보값": st.column_config.NumberColumn(format="%.4f"),
                                    "차이": st.column_config.NumberColumn(format="%+.4f"),
                                    "상대 변화": st.column_config.NumberColumn(format="percent")})
        st.caption("채택 규칙 (trainer와 같음): 새 MAP@12 ≥ 기준 × 0.98 그리고 새 Recall@20 ≥ 기준 × 0.90. "
                   "평가 고객 5,000명 · 정답 1개 기준이라 작은 차이는 측정 오차일 수 있습니다. 교체는 관리자가 결정합니다.")
    else:
        st.caption("재학습 후보 지표가 아직 없습니다. `docker compose run --rm trainer` 실행 후 표시됩니다.")
    choices = [m for m in models if m.get("status") != "active"]
    if not choices:
        return
    with st.expander("운영 모델 교체", expanded=False):
        target = st.selectbox("교체할 모델", choices, key="swap_target",
                              format_func=lambda m: f"{m['id']} · {m['name']} {m['version']} ({m['status']})")
        confirm = st.checkbox(f"운영 모델을 {target['id']}번으로 바꿉니다. 이후 추천 요청부터 이 모델이 쓰입니다 "
                              "(진행 중인 A/B 실험이 있으면 실험 배정이 우선).", key="swap_confirm")
        if st.button("교체 실행", disabled=not confirm, key="swap_run"):
            try:
                done = activate_model(API, int(target["id"]))
                st.success(f"교체 완료: {done['id']} · {done['name']} {done['version']} → {done['status']}. 되돌리려면 이전 모델을 다시 선택하세요.")
            except ValueError as error:
                st.error(str(error))


def main():
    st.set_page_config(page_title="MSRS · 관리자", page_icon="📊", layout="wide")
    st.markdown("""<style>
      .block-container{padding-top:4.5rem;max-width:1440px}
      [data-testid="stSidebar"]{background:#f5f6f8}
      h1{letter-spacing:-.04em} [data-testid="stMetricValue"]{font-weight:650}
      footer{visibility:hidden}
    </style>""", unsafe_allow_html=True)
    page = sidebar()
    st.caption("MSRS / 관리자 · 로컬 평가 워크스페이스")
    if page == "A/B 테스트": ab_page()
    elif page == "시뮬레이터": simulator()
    else: monitoring_page()


if __name__ == "__main__":
    main()
