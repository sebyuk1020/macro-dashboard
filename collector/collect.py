"""매일 실행: 모든 지표를 모아 docs/data.json 을 만든다.

실행: (리포 최상위에서) python collector/collect.py
필요 환경변수: FRED_API_KEY, ECOS_API_KEY
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import analysis as A  # noqa: E402
import indicators as IND  # noqa: E402
import sources as S  # noqa: E402

OUT = os.path.join("docs", "data.json")
HIST = os.path.join("docs", "history")

YAHOO_TICKERS = ["^MOVE", "^VIX", "HYG", "LQD", "IEF", "EUFN", "VGK", "BNP.PA", "GLE.PA", "ACA.PA",
                 "KRW=X", "JPY=X", "EURUSD=X", "CNY=X", "DX-Y.NYB", "CL=F", "BZ=F", "HO=F", "RB=F",
                 "GC=F", "HG=F", "^KS11", "^SOX", "EWY", "SPY", "NVDA", "^GSPC", "^IXIC", "^NDX", "^VKOSPI"] + [t for t, _ in IND.AI_COMPANIES]


def log(*a):
    print(datetime.now().strftime("%H:%M:%S"), *a, flush=True)


def load_prev():
    try:
        with open(OUT, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return {}


def from_prev(prev, sid):
    s = prev.get("series", {}).get(sid)
    if not s or not s.get("dd"):
        return None
    t0 = pd.Timestamp(s["t0"])
    idx, acc = [], 0
    for x in s["dd"]:
        acc += x
        idx.append(t0 + pd.Timedelta(days=acc))
    return pd.Series(s["v"], index=pd.DatetimeIndex(idx), dtype=float)


def trim(meta, s: pd.Series) -> pd.Series:
    s = s.dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    start = "2019-01-01" if meta["freq"] in ("D", "W") else "2012-01-01"
    return s[s.index >= start]


def rnd(x, dec=4):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(float(x), dec)


def pack(meta, s):
    """용량 절약: 시작일 + 날짜 간격(일) 배열 + 값 배열"""
    dec = meta.get("dec", 2) + 1
    days = [(i - s.index[0]).days for i in s.index]
    dd = [days[0]] + [b - a for a, b in zip(days, days[1:])]
    vals = []
    for v in s.values:
        x = rnd(v, dec)
        vals.append(int(x) if x is not None and x == int(x) else x)
    return {"t0": s.index[0].strftime("%Y-%m-%d"), "dd": dd, "v": vals}


def update_history(name, new: dict):
    os.makedirs(HIST, exist_ok=True)
    p = os.path.join(HIST, f"{name}.json")
    old = {}
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            old = json.load(f)
    merged = {**new, **old}  # 이미 저장된 값 우선(첫 발표치 고정)
    # 단, 최근 2개월은 새 값으로 갱신(수정치 반영)
    for k in sorted(new)[-2:]:
        merged[k] = new[k]
    merged = dict(sorted(merged.items()))
    with open(p, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=0)
    return len(merged) - len(old)


def update_history_daily(name, new: dict, dedupe_days: int = 0):
    """일 단위 키 누적. 이미 있는 날짜(수동 입력 포함)는 덮어쓰지 않는다."""
    os.makedirs(HIST, exist_ok=True)
    p = os.path.join(HIST, f"{name}.json")
    old = {}
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            old = json.load(f)
    merged = dict(old)
    for k, v in sorted(new.items()):
        if k in merged:
            continue
        # 같은 값이 앞뒤 7일 안에 이미 있으면 재탕·날짜 오차로 보고 건너뛴다
        if dedupe_days and any(abs((pd.Timestamp(k) - pd.Timestamp(ok)).days) <= dedupe_days
                               and abs(v - ov) < 0.5 for ok, ov in merged.items()):
            continue
        merged[k] = v
    merged = dict(sorted(merged.items()))
    with open(p, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=0)
    return len(merged) - len(old)


def sanitize(o):
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, dict):
        return {k: sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize(v) for v in o]
    if hasattr(o, "item"):
        return sanitize(o.item())
    return o


def main():
    t0 = time.time()
    prev = load_prev()
    data: dict[str, pd.Series] = {}
    status: dict[str, dict] = {}

    # 0) 누적형 지표(뉴스 헤드라인에서 수치 추출)
    for name, q, pat in (
        ("ism", "ISM Manufacturing PMI Report",
         r"Manufacturing PMI®?\s*(?:at|registered|was|of)\s*(?P<v>\d{2}\.\d)"),
        ("ism_prices", "ISM Manufacturing PMI Report Prices Index",
         r"Prices Index[^0-9]{0,40}?(?P<v>\d{2}\.\d)"),
        ("ism_new_orders", "ISM Manufacturing PMI Report New Orders Index",
         r"New Orders Index[^0-9]{0,40}?(?P<v>\d{2}\.\d)"),
        ("ism_production", "ISM Manufacturing PMI Report Production Index",
         r"Production Index[^0-9]{0,40}?(?P<v>\d{2}\.\d)"),
        ("ism_employment", "ISM Manufacturing PMI Report Employment Index",
         r"Employment Index[^0-9]{0,40}?(?P<v>\d{2}\.\d)"),
        ("ism_services", "ISM Services PMI Report",
         r"Services PMI®?\s*(?:at|registered|was|of)\s*(?P<v>\d{2}\.\d)"),
        ("ism_services_new_orders", "ISM Services PMI Report New Orders Index",
         r"New Orders Index[^0-9]{0,40}?(?P<v>\d{2}\.\d)"),
        ("ism_services_employment", "ISM Services PMI Report Employment Index",
         r"Employment Index[^0-9]{0,40}?(?P<v>\d{2}\.\d)"),
        ("ism_services_prices", "ISM Services PMI Report Prices Index",
         r"Prices Index[^0-9]{0,40}?(?P<v>\d{2}\.\d)"),
        ("cb_confidence", "Conference Board consumer confidence index",
         r"(?=.*Conference Board).*?consumer confidence[^0-9]{0,60}?(?:to|at)\s+(?P<v>\d{2,3}\.\d)"),
        ("cb_expectations", "Conference Board Expectations Index",
         r"(?=.*Conference Board).*?Expectations Index[^0-9]{0,60}?(?:to|at|was)\s+(?P<v>\d{2,3}\.\d)"),
        ("manheim", "Manheim Used Vehicle Value Index",
         r"Value Index[^0-9]{0,60}?(?P<v>[12]\d{2}\.\d)"),
    ):
        try:
            vals = S.headline_values(q, pat)
            if name == "manheim":
                try:
                    hist_n = 0
                    hp = os.path.join(HIST, "manheim.json")
                    if os.path.exists(hp):
                        with open(hp, encoding="utf-8") as f:
                            hist_n = len(json.load(f))
                    vals.update(S.manheim(months_back=24 if hist_n < 12 else 3))
                except Exception as e:  # noqa: BLE001
                    log(f"Cox 맨하임 실패: {e}")
            if name.startswith("ism"):
                try:
                    vals.update(S.ism_report()[name])
                except Exception as e:  # noqa: BLE001
                    log(f"ISM 사이트 실패: {e}")
            if name.startswith("cb_"):  # 소비자신뢰지수: 직접 기록한 값은 뉴스 추출로 덮지 않고 빈 달만 채움
                hp_ = os.path.join(HIST, f"{name}.json")
                have = json.load(open(hp_, encoding="utf-8")) if os.path.exists(hp_) else {}
                vals = {k: v for k, v in vals.items() if k not in have}
            added = update_history(name, vals)
            log(f"history {name}: 추출 {len(vals)}개, 신규 {added}개")
        except Exception as e:  # noqa: BLE001
            log(f"history {name} 실패: {e}")

    try:
        added = update_history_daily("softbank_cds", S.softbank_cds_news(), dedupe_days=7)
        log(f"history softbank_cds: 신규 {added}개")
    except Exception as e:  # noqa: BLE001
        log(f"history softbank_cds 실패: {e}")

    # 0-2) 중국 PPI: Investing.com 발표 이력 누적(막히는 경우가 많음) + 뉴스 속보에서 추출(없는 달만 채움)
    try:
        vals = S.investing_history("https://kr.investing.com/economic-calendar/ppi-464")
        added = update_history("china_ppi", vals)
        log(f"history china_ppi: 추출 {len(vals)}개, 신규 {added}개")
    except Exception as e:  # noqa: BLE001
        log(f"history china_ppi 실패: {e}")
    try:
        news = S.china_ppi_news()
        p_ = os.path.join(HIST, "china_ppi.json")
        cur = json.load(open(p_, encoding="utf-8")) if os.path.exists(p_) else {}
        fresh = {k: v for k, v in news.items() if k not in cur}  # 이미 있는 달(수동·Investing)은 건드리지 않음
        if fresh:
            cur.update(fresh)
            with open(p_, "w", encoding="utf-8") as f:
                json.dump(dict(sorted(cur.items())), f, ensure_ascii=False, indent=0)
        log(f"history china_ppi(뉴스): 신규 {fresh if fresh else '없음'}")
    except Exception as e:  # noqa: BLE001
        log(f"history china_ppi 뉴스 실패: {e}")

    # 1) 야후 일괄
    try:
        S.yf_batch(YAHOO_TICKERS)
        log(f"Yahoo {len(S._YF_CACHE)}/{len(YAHOO_TICKERS)}")
    except Exception as e:  # noqa: BLE001
        log("Yahoo 일괄 실패", e)

    allspec = IND.HIDDEN + IND.INDICATORS
    # 2) 직접 수집
    for m in allspec:
        if m["calc"]:
            continue
        try:
            s = m["fetch"]()
            if m["tf"] == "yoy":
                s = s.pct_change(12 if m["freq"] == "M" else 4) * 100
            s = s.dropna()
            if s.empty:
                raise RuntimeError("빈 데이터")
            # 일간 시장 데이터: 이번 수집이 직전 실행보다 뒤처졌으면(한국장 등 지연) 이전 값을 이어 붙인다
            if m["freq"] == "D" and "Yahoo" in m["src"]:
                ps = from_prev(prev, m["id"])
                if ps is not None and len(ps) and ps.index[-1] > s.index[-1] \
                        and (ps.index[-1] - s.index[-1]).days <= 7:
                    s = pd.concat([s, ps[ps.index > s.index[-1]]])
                    log(f"  ↺ {m['id']}: 이전 데이터의 최신값 {ps.index[-1].date()} 유지")
            # 발표됐지만 공식 데이터에 아직 없는 정책금리 결정 반영(공식 시계열이 따라오면 자동 무시)
            try:
                with open(os.path.join(HIST, "policy_announced.json"), encoding="utf-8") as f_:
                    ann = json.load(f_).get(m["id"], {})
                for dk, rec in ann.items():
                    dt = pd.Timestamp(dk)
                    eff = pd.Timestamp(rec["effective"]) if rec.get("effective") else None
                    last_dt, v_ann = s.index[-1], float(rec["value"])
                    # 시행일(effective) 전에는 공식 통계가 구(舊)금리를 날짜만 늘려 보여주므로, 값이 다르면 발표값으로 덮는다
                    if dt >= last_dt or (eff is not None and last_dt < eff and float(s.iloc[-1]) != v_ann):
                        new_last = max(dt, last_dt)
                        s = s[s.index < dt]  # 발표일 이후의 구(舊)값은 발표값으로 교체
                        add = pd.Series([v_ann] * len({dt, new_last}), index=sorted({dt, new_last}))
                        s = pd.concat([s, add])
                        log(f"  ➕ {m['id']}: 발표 반영 {dk} → {rec['value']} ({rec.get('note','')[:40]})")
            except FileNotFoundError:
                pass
            data[m["id"]] = s
            status[m["id"]] = {"ok": True, "last": s.index[-1].strftime("%Y-%m-%d")}
        except Exception as e:  # noqa: BLE001
            ps = from_prev(prev, m["id"])
            msg = str(e)[:200]
            if ps is not None:
                data[m["id"]] = ps
                status[m["id"]] = {"ok": False, "err": msg, "cached": True}
            else:
                status[m["id"]] = {"ok": False, "err": msg}
            log(f"  ✗ {m['id']}: {msg}")
    # 2-2) 최신성 점검: 일간 지표의 마지막 날짜가 4일 넘게 뒤처지면 경고
    cutoff = pd.Timestamp.today().normalize() - pd.Timedelta(days=4)
    for m in allspec:
        s_ = data.get(m["id"])
        if m["freq"] == "D" and not m["calc"] and s_ is not None and len(s_) and s_.index[-1] < cutoff:
            log(f"  ⚠ 오래된 데이터: {m['id']} 마지막 {s_.index[-1].date()}")
            status.setdefault(m["id"], {})["stale"] = True
    # 3) 계산 지표 (의존 순서대로)
    pending = [m for m in allspec if m["calc"]]
    for _ in range(4):
        rest = []
        for m in pending:
            if all(d in data for d in m["deps"]):
                try:
                    s = m["calc"](data).dropna()
                    s = s[~s.isin([float("inf"), float("-inf")])]
                    if s.empty:
                        raise RuntimeError("계산 결과 없음")
                    data[m["id"]] = s
                    status[m["id"]] = {"ok": all(status.get(d, {}).get("ok") for d in m["deps"])}
                except Exception as e:  # noqa: BLE001
                    status[m["id"]] = {"ok": False, "err": f"계산 실패: {e}"[:200]}
                    log(f"  ✗ {m['id']}: {e}")
            else:
                rest.append(m)
        pending = rest
    for m in pending:
        miss = [d for d in m["deps"] if d not in data]
        status[m["id"]] = {"ok": False, "err": f"재료 없음: {miss}"}

    # 4) 요약
    series, rows = {}, {}
    for m in allspec:
        if m["id"] not in data:
            continue
        s = trim(m, data[m["id"]])
        if s.empty:
            continue
        series[m["id"]] = pack(m, s)
        if m["sub"] != "_":
            rows[m["id"]] = {k: (rnd(v) if isinstance(v, float) else v)
                             for k, v in A.summarize(m, data[m["id"]]).items()}

    cyc = {}
    try:
        cyc = A.cycle(data)
    except Exception:  # noqa: BLE001
        log("cycle 실패\n" + traceback.format_exc())
    rad = {}
    try:
        rad = A.radar(data, {m["id"]: m["name"] for m in allspec})
    except Exception:  # noqa: BLE001
        log("radar 실패\n" + traceback.format_exc())
    trd = []
    try:
        trd = A.trend(data)
    except Exception:  # noqa: BLE001
        log("trend 실패\n" + traceback.format_exc())
    crv = {}
    try:
        crv = A.curve(data)
    except Exception:  # noqa: BLE001
        log("curve 실패\n" + traceback.format_exc())
    bt = prev.get("backtest", {})
    try:
        if not bt or bt.get("asof", "")[:7] != datetime.now().strftime("%Y-%m"):  # 월 1회 갱신
            bt = A.backtest(lambda sid: S.fred(sid, "1980-01-01"))
            bt["asof"] = datetime.now().strftime("%Y-%m-%d")
            log("backtest", json.dumps(bt, ensure_ascii=False))
    except Exception:  # noqa: BLE001
        log("backtest 실패\n" + traceback.format_exc())
    comm = {}
    try:
        comm = A.commentary(rows, cyc)
    except Exception:  # noqa: BLE001
        log("commentary 실패\n" + traceback.format_exc())

    # 5) 국채 입찰
    auctions = prev.get("auctions", [])
    try:
        auctions = S.treasury_auctions()
        status["auctions"] = {"ok": True}
    except Exception as e:  # noqa: BLE001
        status["auctions"] = {"ok": False, "err": str(e)[:200], "cached": bool(auctions)}

    # 6) 기업 재무(SEC)
    corp = prev.get("corp", {})
    for tk, nm in IND.AI_COMPANIES:
        try:
            f = S.sec_fundamentals(tk)
            entry = {"name": nm}
            if "capex_q" in f:
                cq = f["capex_q"].sort_index()
                entry["capex_q"] = {"d": [i.strftime("%Y-%m-%d") for i in cq.index],
                                    "v": [rnd(v, 3) for v in cq.values]}
                entry["capex_ttm"] = rnd(cq.iloc[-4:].sum(), 2) if len(cq) >= 4 else None
                entry["capex_ttm_prev"] = rnd(cq.iloc[-8:-4].sum(), 2) if len(cq) >= 8 else None
            if "debt" in f:
                db = f["debt"].sort_index()
                entry["debt"] = {"d": [i.strftime("%Y-%m-%d") for i in db.index],
                                 "v": [rnd(v, 3) for v in db.values]}
                entry["debt_last"] = rnd(db.iloc[-1], 2)
                yago = db[db.index <= db.index[-1] - pd.Timedelta(days=330)]
                entry["debt_yago"] = rnd(yago.iloc[-1], 2) if len(yago) else None
            corp[tk] = entry
            status[f"sec_{tk}"] = {"ok": True}
            time.sleep(0.3)
        except Exception as e:  # noqa: BLE001
            status[f"sec_{tk}"] = {"ok": False, "err": str(e)[:200], "cached": tk in corp}
            log(f"  ✗ SEC {tk}: {e}")

    # 7) 뉴스
    news = {}
    for grp, qs in IND.NEWS_QUERIES.items():
        news[grp] = []
        for label, q in qs:
            try:
                items = S.google_news(q, days=21, n=6)
            except Exception as e:  # noqa: BLE001
                items = prev.get("news", {}).get(grp, [])
                items = next((x["items"] for x in items if x.get("label") == label), [])
                log(f"  ✗ news {label}: {e}")
            news[grp].append({"label": label, "items": items})
    cb = {}
    for bank, feeds in IND.CB_FEEDS.items():
        items = []
        for kind, src in feeds:
            try:
                if kind == "rss":
                    got = S.rss(src, 8)
                elif kind == "news_ko":
                    got = S.google_news(src, lang="ko", days=60, n=8)
                else:
                    got = S.google_news(src, days=60, n=8)
                items.extend(got)
            except Exception as e:  # noqa: BLE001
                log(f"  ✗ cb {bank}/{kind}: {e}")
        seen, uniq = set(), []
        for it in sorted(items, key=lambda x: x.get("date", ""), reverse=True):
            k = it["title"][:60]
            if k in seen:
                continue
            seen.add(k)
            uniq.append(it)
        cb[bank] = uniq[:10] or prev.get("cb", {}).get(bank, [])

    meta = []
    for m in IND.INDICATORS:
        meta.append({k: m[k] for k in ("id", "name", "cat", "sub", "unit", "freq", "src", "risk", "desc",
                                       "proxy", "dec")})
    ok = sum(1 for m in IND.INDICATORS if status.get(m["id"], {}).get("ok"))
    out = {
        "updated": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "categories": IND.CATEGORIES,
        "meta": meta,
        "rows": rows,
        "series": series,
        "status": status,
        "cycle": cyc, "backtest": bt, "radar": rad, "trend": trd, "curve": crv,
        "commentary": comm,
        "auctions": auctions,
        "corp": corp,
        "news": news,
        "cb": cb,
        "health": {"ok": ok, "total": len(IND.INDICATORS), "seconds": round(time.time() - t0)},
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(sanitize(out), f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    log(f"완료: {ok}/{len(IND.INDICATORS)} 지표 정상, {os.path.getsize(OUT)/1e6:.2f}MB, {time.time()-t0:.0f}초")
    bad = [f"{k}: {v.get('err')}" for k, v in status.items() if not v.get("ok")]
    if bad:
        log("실패 목록:\n  " + "\n  ".join(bad))


if __name__ == "__main__":
    main()
