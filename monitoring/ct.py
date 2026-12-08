"""CT 루프 (A3): 서버 지표 → runner 판정 → trainer 실행 → finish_training 기록. 운영 교체는 하지 않는다.

한 번(tick)에 하는 일
  1. GET /models 로 운영 중(active) 모델을 찾는다.
  2. 닫힌 집계 구간마다 GET /metrics/window(model_version_id=운영 모델) → observe(): CTR · HitRate 알림만 기록.
     모델이 바뀌면 identity가 달라지므로 스트림(streams)을 따로 둔다.
     롤백 권고: 모델이 바뀐 뒤 새 모델의 구간 CTR이 consecutive_windows번 연속 직전 모델 최근 평균의
     (1 − rollback_ctr_relative_drop) 미만이면 rollback_recommended 알림 (교체 · 되돌리기는 대시보드에서 사람이).
     메모리: GET /health 의 memory_rss_mb ≥ memory_rss_mb_maximum 이면 memory_high 알림 (넘을 때 한 번).
  3. GET /metrics/log-delta?since_event_id=<마지막 학습 이벤트>&types=click,add_to_cart,purchase
     → 학습에 쓰는 새 비 setup 로그가 임계값 이상이면 재학습 요청 (노출 view는 세지 않음).
     기준점 = max(상태에 저장된 값, 운영 모델 params.trained_until_event_id) — trainer와 같은 카운터.
  4. 요청이 있으면 trainer_command(기본 docker compose --profile trainer run --rm -T trainer python -m recsys.retrain)를
     실행하고, 마지막에 출력되는 보고 JSON을 finish_training_report()로 기록한다 (MAP@12 ×0.98 · Recall ×0.90 규칙).
     실패하면 failed로 두고 trainer_max_attempts까지 다음 tick에 다시 시도하고, 그래도 실패하면
     trainer_retry_cooldown_minutes 뒤에 새 요청을 만든다 (상태 파일을 손으로 고칠 필요 없음).

python -m monitoring.ct --state simulator/runs/monitor_ct/monitor_state.json            # 한 번 (repo 루트에서)
python -m monitoring.ct --state simulator/runs/monitor_ct/monitor_state.json --watch    # interval_seconds마다
python -m monitoring.ct --state ... --dry-run                                           # trainer 명령만 기록, 실행 안 함

표준 라이브러리만 쓴다 (호스트에서 실행 — trainer는 docker compose로 띄운다).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

from monitoring.runner import finish_training_report, observe

OPEN = ('requested', 'failed')


def http_api(base: str, timeout: float = 30):
    def get(path, params=None):
        url = base.rstrip('/') + path + ('?' + urllib.parse.urlencode(params) if params else '')
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode('utf-8'))
    return get


def run_command(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return p.returncode, p.stdout, p.stderr


def parse_report(stdout: str) -> dict:
    """trainer는 학습 로그를 찍은 뒤 마지막에 보고 dict를 json.dumps(indent=2)로 출력한다 → 마지막 '{' 줄부터 읽는다."""
    lines = stdout.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].rstrip() == '{':
            try:
                obj = json.loads('\n'.join(lines[i:]))
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    raise ValueError('trainer report JSON not found in stdout')


def closed_windows(now: datetime, minutes: int, last_end: str | None, limit: int):
    """now 이전에 끝난 [start, end) 구간들. 처음이면 직전 구간 하나만 (과거를 거슬러 채우지 않음)."""
    step = timedelta(minutes=minutes)
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    end = epoch + ((now - epoch) // step) * step
    start = datetime.fromisoformat(last_end) if last_end else end - step
    out = []
    while start + step <= end and len(out) < limit:
        out.append((start, start + step))
        start += step
    return out


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def _open_job(state, max_attempts):
    for job in state.get('jobs', []):
        if job['status'] == 'requested' or (job['status'] == 'failed' and job.get('attempts', 0) < max_attempts):
            return job
    return None


def _cooling_down(state, policy, now) -> bool:
    """최대 시도까지 실패한 요청 뒤에는 trainer_retry_cooldown_minutes(60분) 동안 새 요청을 만들지 않는다.
    지나면 다시 요청한다 — 영구 정지하지 않음 (#70 리뷰)."""
    cooldown = timedelta(minutes=policy.get('trainer_retry_cooldown_minutes', 60))
    failed = [j for j in state.get('jobs', []) if j['status'] == 'failed' and j.get('failed_at')]
    return bool(failed) and now - datetime.fromisoformat(failed[-1]['failed_at']) < cooldown


def _record_ctr(state, model, w, policy):
    """모델별 최근 구간 CTR (노출 minimum_views 이상인 구간만, 최근 24개). 모델이 바뀌면 새 항목."""
    hist = state.setdefault('model_history', [])
    if not hist or hist[-1]['model_id'] != model['id']:
        hist.append({'model_id': model['id'], 'model': f"{model['name']}-{model['version']}", 'ctr': [], 'rollback_alerted': False})
        del hist[:-5]
    if w.get('views', 0) >= policy.get('minimum_views', 1):
        hist[-1]['ctr'] = (hist[-1]['ctr'] + [w['clicks'] / w['views']])[-24:]


def _rollback_check(state, model, policy, now):
    drop, n = policy.get('rollback_ctr_relative_drop'), policy.get('consecutive_windows', 3)
    hist = state.get('model_history', [])
    if not drop or len(hist) < 2 or hist[-1]['model_id'] != model['id'] or hist[-1]['rollback_alerted']:
        return
    prev, cur = hist[-2], hist[-1]
    if len(prev['ctr']) < n or len(cur['ctr']) < n:
        return
    base = sum(prev['ctr']) / len(prev['ctr'])
    if all(v < base * (1 - drop) for v in cur['ctr'][-n:]):
        state['alerts'].append({'kind': 'rollback_recommended', 'model_version_id': cur['model_id'], 'model': cur['model'],
                                'rollback_to_model_version_id': prev['model_id'], 'rollback_to': prev['model'],
                                'previous_ctr_mean': base, 'recent_ctr': cur['ctr'][-n:], 'relative_drop_threshold': drop,
                                'at': _iso(now)})
        cur['rollback_alerted'] = True


def _memory_check(state, api, policy, now):
    limit = policy.get('memory_rss_mb_maximum')
    if not limit:
        return
    try:
        rss = api('/health').get('memory_rss_mb')
    except Exception as e:                                       # noqa: BLE001 — 운용 지표 실패가 루프를 멈추지 않게
        state['memory_rss_mb'] = None
        state['last_note'] = f'health check failed: {e}'
        return
    state['memory_rss_mb'] = rss
    high = rss is not None and rss >= limit
    if high and not state.get('memory_high'):
        state['alerts'].append({'kind': 'memory_high', 'value': rss, 'threshold': limit, 'at': _iso(now)})
    state['memory_high'] = high


def tick(state: dict, api, policy: dict, now: datetime, run=run_command, dry_run: bool = False) -> dict:
    state = json.loads(json.dumps(state))
    state.setdefault('alerts', []); state.setdefault('jobs', []); streams = state.setdefault('streams', {})
    max_attempts = policy.get('trainer_max_attempts', 2)

    active = [m for m in api('/models') if m.get('status') == 'active']
    if not active:
        state['last_note'] = 'no active model'
        return state
    model = active[-1]

    # 2. 지표 구간 → 알림 (학습 요청은 3에서 log-delta로)
    for start, end in closed_windows(now, policy.get('window_minutes', 60), state.get('last_window_end'),
                                     policy.get('max_windows_per_tick', 24)):
        w = api('/metrics/window', {'start': _iso(start), 'end': _iso(end), 'model_version': f"{model['name']}-{model['version']}",
                                    'source': 'all', 'cohort': policy.get('cohort', 'all'), 'model_version_id': model['id']})
        key = '|'.join(str(w[k]) for k in ('model_version', 'source', 'cohort', 'metric_definition_version'))
        before = len(streams.get(key, {}).get('alerts', []))
        streams[key] = observe(streams.get(key, {}), w, policy, request_jobs=False)
        _record_ctr(state, model, w, policy)
        state['alerts'] += [{**a, 'stream': key} for a in streams[key]['alerts'][before:]]
        state['last_window_end'] = _iso(end)
        # 대시보드 모니터링 페이지가 읽는 키 (runner 상태 파일과 같은 모양)
        state.update(identity=streams[key]['identity'], latest=streams[key]['latest'], stream=key)

    _rollback_check(state, model, policy, now)
    _memory_check(state, api, policy, now)

    # 3. 새 로그 → 재학습 요청 (trainer와 같은 기준점)
    since = max(int(state.get('since_event_id', 0)), int(model.get('params', {}).get('trained_until_event_id', 0)))
    params = {'since_event_id': since}
    if policy.get('training_event_types'):        # 학습에 쓰는 타입만 센다 — 노출 view가 임계값을 채우지 않게
        params['types'] = ','.join(policy['training_event_types'])
    d = api('/metrics/log-delta', params)
    if d.get('reset_detected'):
        state['alerts'].append({'kind': 'log_counter_reset', 'since_event_id': since, 'max_event_id': d['max_event_id'],
                                'at': _iso(now)})
        since = int(d['max_event_id'])
        d = {**d, 'delta': 0}
    state['since_event_id'] = since
    state['latest_log_delta'] = {'since_event_id': since, 'delta': d['delta'], 'max_event_id': d['max_event_id'], 'at': _iso(now)}
    threshold = policy['training_log_threshold']
    if model['name'] != 'ume':
        state['last_note'] = f"active model {model['name']} is not ume — retraining not requested"
    elif d['delta'] >= threshold and _open_job(state, max_attempts) is None and not _cooling_down(state, policy, now):
        state['jobs'].append({'version': f"candidate-{len(state['jobs']) + 1:06d}", 'status': 'requested',
                              'reason': 'new_nonsetup_log_threshold', 'since_event_id': since, 'logs_delta': d['delta'],
                              'max_event_id': d['max_event_id'], 'base_model_version_id': model['id'],
                              'requested_at': _iso(now), 'attempts': 0, 'active_model_unchanged': True})

    # 4. trainer 실행 → 결과 기록
    job = _open_job(state, max_attempts)
    if job is None:
        return state
    cmd = list(policy['trainer_command']) + ['--base', str(job['base_model_version_id']), '--min-new-logs', str(threshold),
                                             '--tolerance', str(policy.get('training_map_tolerance', 0.02)),
                                             '--recall-tolerance', str(policy.get('training_recall_tolerance', 0.10))]
    job['command'] = cmd
    if dry_run:
        job['dry_run'] = True
        return state
    job.pop('dry_run', None)                      # 앞선 --dry-run 표시가 실제 실행 기록에 남지 않도록
    job['attempts'] = job.get('attempts', 0) + 1
    job['started_at'] = _iso(now)
    code, out, err = run(cmd)
    try:                                           # 1) trainer 자체가 실패 → 재시도 대상
        if code != 0:
            raise RuntimeError(f'trainer exit {code}')
        report = parse_report(out)
    except (RuntimeError, ValueError) as e:
        job.update(status='failed', error=str(e), stderr_tail=(err or '')[-2000:], failed_at=_iso(now))
        if job['attempts'] >= max_attempts:
            state['alerts'].append({'kind': 'trainer_failed', 'version': job['version'], 'error': str(e), 'at': _iso(now)})
        return state
    # 2) trainer는 끝났다 (후보가 이미 등록됐을 수 있음) → 기록 문제는 재시도하지 않는다. 재시도하면 같은 로그로 후보가 또 생긴다
    version = job['version']
    try:
        state = finish_training_report(state, version, report, policy.get('trainer_path_map'), policy)
        job = next(j for j in state['jobs'] if j['version'] == version)
        if job['status'] == 'artifact_missing':
            state['alerts'].append({'kind': 'artifact_missing', 'version': version, 'registered_version_id': job.get('registered_version_id'),
                                    'at': _iso(now)})
    except ValueError as e:                        # 보고 형식 이상 등
        job.update(status='record_failed', error=str(e), registered_version_id=report.get('registered_version_id'),
                   trained_through_event_id=report.get('max_event_id'), active_model_unchanged=True)
        state['alerts'].append({'kind': 'report_record_failed', 'version': version, 'error': str(e),
                                'registered_version_id': report.get('registered_version_id'), 'at': _iso(now)})
    through = job.get('trained_through_event_id')
    if through is None and report.get('status') != 'trained':
        through = report.get('since_event_id')
    if through is not None:
        state['since_event_id'] = max(state['since_event_id'], int(through))
    return state


def save(path: Path, state: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--api', default='http://localhost:8000')
    p.add_argument('--state', type=Path, required=True)
    p.add_argument('--policy', type=Path, default=Path(__file__).with_name('policy.json'))
    p.add_argument('--watch', action='store_true')
    p.add_argument('--dry-run', action='store_true', help='trainer 명령을 기록만 하고 실행하지 않음')
    a = p.parse_args()
    policy = json.loads(a.policy.read_text(encoding='utf-8'))
    api = http_api(a.api)
    while True:
        state = json.loads(a.state.read_text(encoding='utf-8')) if a.state.exists() else {}
        try:
            updated = tick(state, api, policy, datetime.now(timezone.utc), dry_run=a.dry_run)
        except OSError as e:       # URLError · ConnectionResetError · timeout: api가 아직 뜨는 중이거나 꺼짐
            print(f'api 연결 실패 ({a.api}): {e} — api가 준비됐는지 확인 (curl {a.api}/health)', flush=True)
            if not a.watch:
                raise SystemExit(1)
            time.sleep(policy['interval_seconds'])
            continue
        if updated != state:
            save(a.state, updated)
            print(json.dumps({'alerts': updated['alerts'][-3:], 'jobs': updated['jobs'][-1:],
                              'log_delta': updated.get('latest_log_delta')}, ensure_ascii=False), flush=True)
        if not a.watch:
            break
        time.sleep(policy['interval_seconds'])


if __name__ == '__main__':
    main()
