"""데이터 소스별 수집 함수.

모든 함수는 pandas.Series(index=DatetimeIndex, values=float)를 돌려주거나
실패하면 예외를 던진다. 예외는 collect.py가 잡아서 이전 데이터를 유지한다.
"""
from __future__ import annotations

import io
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

import functools

import pandas as pd
import requests

START = "2015-01-01"
UA = os.environ.get(
    "SEC_UA", "MacroDashboard personal-research macro.dashboard.user@gmail.com"
)
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": BROWSER_UA})


_HOST_FAILS: dict[str, int] = {}


def get(url, params=None, headers=None, timeout=30, tries=3):
    """같은 사이트가 연속 3번 응답하지 않으면 그 사이트는 이번 실행에서 건너뛴다(차단 대비)."""
    host = url.split("/")[2]
    if _HOST_FAILS.get(host, 0) >= 3:
        raise RuntimeError(f"{host} 응답 없음(이번 실행에서 건너뜀)")
    last = None
    for i in range(tries):
        try:
            r = SESSION.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code == 200:
                _HOST_FAILS[host] = 0
                return r
            last = RuntimeError(f"HTTP {r.status_code} {url[:120]}")
            if r.status_code in (400, 401, 403, 404):
                break
        except (requests.Timeout, requests.ConnectionError) as e:
            last = e
            _HOST_FAILS[host] = _HOST_FAILS.get(host, 0) + 1
            if _HOST_FAILS[host] >= 3:
                break
        except Exception as e:  # noqa: BLE001
            last = e
        time.sleep(2 * (i + 1))
    raise last


def _clean(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").dropna()
    s.index = pd.to_datetime(s.index)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


# ---------------------------------------------------------------- FRED
FRED_KEY = os.environ.get("FRED_API_KEY", "")


def fred_csv(series_id: str, start: str = START) -> pd.Series:
    """API 키 없이 쓰는 FRED 그래프 CSV 다운로드(웹사이트의 'Download' 버튼과 같은 경로)."""
    r = get("https://fred.stlouisfed.org/graph/fredgraph.csv",
            params={"id": series_id, "cosd": start}, timeout=20, tries=2)
    df = pd.read_csv(io.StringIO(r.text))
    s = df.set_index(df.columns[0])[df.columns[1]].replace(".", None)
    out = _clean(s)
    if out.empty:
        raise RuntimeError(f"FRED CSV {series_id} 빈 데이터")
    return out


def fred(series_id: str, start: str = START) -> pd.Series:
    if not FRED_KEY:
        return fred_csv(series_id, start)
    try:
        return _fred_api(series_id, start)
    except Exception as e:  # noqa: BLE001
        if "HTTP 4" in str(e):  # 잘못된 시리즈 ID 등: CSV로 재시도해도 소용없음
            raise
        return fred_csv(series_id, start)


def _fred_api(series_id: str, start: str = START) -> pd.Series:
    r = get(
        "https://api.stlouisfed.org/fred/series/observations",
        params={
            "series_id": series_id,
            "api_key": FRED_KEY,
            "file_type": "json",
            "observation_start": start,
        },
    )
    obs = r.json()["observations"]
    s = pd.Series({o["date"]: o["value"] for o in obs})
    s = s.replace(".", None)
    out = _clean(s)
    if out.empty:
        raise RuntimeError(f"FRED {series_id} 빈 데이터")
    return out


# ---------------------------------------------------------------- ECOS (한국은행)
ECOS_KEY = os.environ.get("ECOS_API_KEY", "")


def _ecos_items(stat: str):
    url = f"https://ecos.bok.or.kr/api/StatisticItemList/{ECOS_KEY}/json/kr/1/2000/{stat}"
    js = get(url).json()
    return js.get("StatisticItemList", {}).get("row", [])


def ecos(stat: str, cycle: str, item: str | None = None, item_name: str | None = None,
         start: str = START) -> pd.Series:
    """item 코드가 없으면 item_name(공백 무시, 부분일치)으로 찾는다."""
    if not ECOS_KEY:
        raise RuntimeError("ECOS_API_KEY 없음")
    if item is None:
        want = item_name.replace(" ", "")
        cands = [r for r in _ecos_items(stat)
                 if want in r.get("ITEM_NAME", "").replace(" ", "")
                 and r.get("CYCLE") == cycle]
        if not cands:
            raise RuntimeError(f"ECOS {stat} 항목 '{item_name}' 없음")
        item = cands[0]["ITEM_CODE"]
    d0 = pd.Timestamp(start)
    today = pd.Timestamp.today()
    if cycle == "D":
        s0, s1 = d0.strftime("%Y%m%d"), today.strftime("%Y%m%d")
    elif cycle == "M":
        s0, s1 = d0.strftime("%Y%m"), today.strftime("%Y%m")
    elif cycle == "Q":
        s0, s1 = f"{d0.year}Q1", f"{today.year}Q4"
    else:
        s0, s1 = str(d0.year), str(today.year)
    url = (f"https://ecos.bok.or.kr/api/StatisticSearch/{ECOS_KEY}/json/kr/1/100000/"
           f"{stat}/{cycle}/{s0}/{s1}/{item}")
    js = get(url).json()
    if "StatisticSearch" not in js:
        raise RuntimeError(f"ECOS {stat}/{item}: {str(js)[:200]}")
    rows = js["StatisticSearch"]["row"]
    if rows:
        r0, r1 = rows[0], rows[-1]
        print(f"[진단] ECOS {stat}/{item}: {r0.get('STAT_NAME','')[:30]} | {r0.get('ITEM_NAME1','')} {r0.get('ITEM_NAME2','')} "
              f"| 단위={r0.get('UNIT_NAME','')} | 마지막 {r1.get('TIME')}={r1.get('DATA_VALUE')}", flush=True)

    def to_date(t):
        if cycle == "D":
            return pd.to_datetime(t, format="%Y%m%d")
        if cycle == "M":
            return pd.to_datetime(t, format="%Y%m") + pd.offsets.MonthEnd(0)
        if cycle == "Q":
            y, q = t.split("Q")
            return pd.Timestamp(int(y), int(q) * 3, 1) + pd.offsets.MonthEnd(0)
        return pd.Timestamp(int(t), 12, 31)

    s = pd.Series({to_date(r["TIME"]): r["DATA_VALUE"] for r in rows})
    return _clean(s)


# ---------------------------------------------------------------- Yahoo Finance
_YF_CACHE: dict[str, pd.Series] = {}


def yahoo_chart(ticker: str, rng: str = "1mo") -> pd.Series:
    """야후 차트 API 직접 호출(yfinance와 다른 경로). 거래소 현지 날짜 기준 종가."""
    r = get(f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}",
            params={"range": rng, "interval": "1d"}, headers={"User-Agent": "Mozilla/5.0"}, tries=2)
    res = r.json()["chart"]["result"][0]
    off = res["meta"].get("gmtoffset", 0)
    ts = res["timestamp"]
    cl = res["indicators"]["quote"][0]["close"]
    idx = [pd.Timestamp(t + off, unit="s").normalize() for t in ts]
    return _clean(pd.Series(cl, index=idx))


def yf_batch(tickers: list[str], start: str = "2019-01-01"):
    import yfinance as yf

    data = yf.download(tickers, start=start, auto_adjust=True, progress=False,
                       group_by="ticker", threads=True)
    for t in tickers:
        try:
            if isinstance(data.columns, pd.MultiIndex):
                col = data[t]["Close"]
            else:
                col = data["Close"]
            s = _clean(col)
            if not s.empty:
                _YF_CACHE[t] = s
        except Exception:  # noqa: BLE001
            pass
    # 최신성 보정: 일괄 다운로드는 시간대/지연 때문에 직전 거래일(특히 한국장)이 빠지는 경우가 있어,
    # 종목별 최근 1개월 이력을 따로 받아 더 최신이면 덮어쓴다.
    for t in tickers:
        try:
            h = yf.Ticker(t).history(period="1mo", auto_adjust=True)
            r = _clean(h["Close"])
            if getattr(r.index, "tz", None) is not None:
                r.index = r.index.tz_localize(None)
            r.index = r.index.normalize()
            if r.empty:
                continue
            base = _YF_CACHE.get(t)
            if base is None:
                continue  # 아래 개별 재시도 경로가 전체 이력을 받는다
            try:  # 차트 API가 더 최신이면 그쪽을 채택
                c = yahoo_chart(t)
                if len(c) and c.index[-1] > r.index[-1]:
                    r = pd.concat([r[r.index < c.index[0]], c])
            except Exception:  # noqa: BLE001
                pass
            if t in ("^KS11", "^SOX"):
                print(f"    [진단] {t} 일괄 마지막 {base.index[-1].date()} / 개별 {r.index[-1].date()}={r.iloc[-1]:.2f}", flush=True)
            if r.index[-1] > base.index[-1]:
                print(f"    (최신성 보정) {t}: {base.index[-1].date()} → {r.index[-1].date()}", flush=True)
            merged = pd.concat([base[base.index < r.index[0]], r])
            _YF_CACHE[t] = merged[~merged.index.duplicated(keep="last")].sort_index()
        except Exception:  # noqa: BLE001
            pass
    # 개별 재시도
    for t in tickers:
        if t in _YF_CACHE:
            continue
        try:
            h = yf.Ticker(t).history(start=start, auto_adjust=True)
            s = _clean(h["Close"])
            s.index = s.index.tz_localize(None) if s.index.tz is not None else s.index
            if not s.empty:
                _YF_CACHE[t] = s
        except Exception:  # noqa: BLE001
            pass


def yahoo(ticker: str) -> pd.Series:
    if ticker not in _YF_CACHE:
        yf_batch([ticker])
    if ticker not in _YF_CACHE:
        raise RuntimeError(f"Yahoo {ticker} 실패")
    s = _YF_CACHE[ticker]
    if getattr(s.index, "tz", None) is not None:
        s.index = s.index.tz_localize(None)
    # 야후가 일시적으로 빠뜨린 종가를 수동 보정 파일(docs/history/manual_prices.json)로 채운다(없는 날짜만)
    try:
        import json as _j
        with open("docs/history/manual_prices.json", encoding="utf-8") as f:
            fix = _j.load(f).get(ticker, {})
        add = {pd.Timestamp(k): float(v) for k, v in fix.items() if pd.Timestamp(k) not in s.index}
        if add:
            s = pd.concat([s, pd.Series(add)]).sort_index()
            _YF_CACHE[ticker] = s
    except FileNotFoundError:
        pass
    return s


KRX_KEY = os.environ.get("KRX_API_KEY", "")
_KRX_HIST = "docs/history/vkospi.json"


def vkospi_krx(max_calls: int = 320) -> pd.Series:
    """KRX 오픈API(파생상품지수 시세정보)에서 코스피200 변동성지수 종가를 하루씩 받아 history에 누적한다.
    첫 실행은 최근 약 1년 반을 채우고, 이후에는 새 영업일만 추가한다."""
    import json as _json
    if not KRX_KEY:
        raise RuntimeError("KRX_API_KEY 없음")
    hist = {}
    if os.path.exists(_KRX_HIST):
        hist = _json.load(open(_KRX_HIST))
    today = pd.Timestamp.today().normalize()
    start = today - pd.Timedelta(days=550)
    if hist:
        start = max(start, pd.Timestamp(max(hist)) + pd.Timedelta(days=1))
    days = [d for d in pd.date_range(start, today) if d.weekday() < 5 and d.strftime("%Y-%m-%d") not in hist]
    days = days[-max_calls:]
    # 진단: 인증 응답 본문을 한 번 출력(키 값은 출력하지 않음)
    try:
        import requests as _rq
        _r = _rq.get("https://data-dbg.krx.co.kr/svc/apis/idx/drvprod_dd_trd",
                     params={"basDd": (today - pd.Timedelta(days=3)).strftime("%Y%m%d")},
                     headers={"AUTH_KEY": KRX_KEY.strip()}, timeout=20)
        print(f"    KRX 진단: HTTP {_r.status_code} 키길이={len(KRX_KEY)} 본문={_r.text[:300]!r}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"    KRX 진단 실패: {str(e)[:150]}", flush=True)
    ok = fail = 0
    for d in days:
        try:
            r = get("https://data-dbg.krx.co.kr/svc/apis/idx/drvprod_dd_trd",
                    params={"basDd": d.strftime("%Y%m%d")}, headers={"AUTH_KEY": KRX_KEY.strip()}, tries=2, timeout=20)
            js = r.json()
        except Exception as e:  # noqa: BLE001
            fail += 1
            if fail == 1:
                print(f"    KRX 호출 실패: {str(e)[:200]}", flush=True)
            if fail >= 5 and ok == 0:
                raise RuntimeError(f"KRX 연속 실패(인증·이용신청 확인 필요): {str(e)[:150]}")
            continue
        rows = js.get("OutBlock_1") or []
        if not rows:
            if ok == 0 and fail == 0 and d == days[0]:
                print(f"    KRX 응답 예시: {str(js)[:300]}", flush=True)
            continue  # 휴장일
        hit = [x for x in rows if "변동성" in str(x.get("IDX_NM", ""))]
        if not hit:
            if ok == 0:
                print(f"    KRX 지수 이름 예시: {[x.get('IDX_NM') for x in rows][:15]}", flush=True)
            continue
        try:
            hist[d.strftime("%Y-%m-%d")] = float(str(hit[0]["CLSPRC_IDX"]).replace(",", ""))
            ok += 1
        except Exception:  # noqa: BLE001
            continue
    if ok:
        os.makedirs(os.path.dirname(_KRX_HIST), exist_ok=True)
        _json.dump(hist, open(_KRX_HIST, "w"))
    if len(hist) < 20:
        raise RuntimeError(f"KRX VKOSPI 데이터 부족({len(hist)}건)")
    s = pd.Series({pd.Timestamp(k): v for k, v in hist.items()}).sort_index()
    print(f"KRX VKOSPI 사용: n={len(s)}, 새로 {ok}건, 최신 {s.index[-1].date()} = {s.iloc[-1]}", flush=True)
    return s


def naver_index(code: str, pages: int = 12) -> pd.Series:
    """네이버 증권 모바일 API의 지수 일별 종가(VKOSPI 등). 한 페이지 60건."""
    rows = []
    for pg in range(1, pages + 1):
        js = get(f"https://m.stock.naver.com/api/index/{code}/price",
                 params={"pageSize": 60, "page": pg},
                 headers={"User-Agent": "Mozilla/5.0"}, tries=2).json()
        if not isinstance(js, list) or not js:
            break
        rows += js
        if len(js) < 60:
            break
    if not rows:
        raise RuntimeError(f"네이버 {code} 데이터 없음")
    d = {pd.Timestamp(r["localTradedAt"][:10]): float(str(r["closePrice"]).replace(",", "")) for r in rows}
    s = pd.Series(d).sort_index()
    if len(s) < 20:
        raise RuntimeError(f"네이버 {code} 데이터 부족({len(s)})")
    print(f"네이버 {code} 사용: n={len(s)}, 최신 {s.index[-1].date()} = {s.iloc[-1]}", flush=True)
    return s


# ---------------------------------------------------------------- 뉴욕연은 (SOFR 거래량 등)
@functools.lru_cache(maxsize=None)
def _nyfed_rows(kind: str, start: str):
    end = date.today().isoformat()
    url = f"https://markets.newyorkfed.org/api/rates/{kind}/search.json"
    return get(url, params={"startDate": start, "endDate": end}).json().get("refRates", [])


def nyfed_rate(kind: str, field: str, start: str = "2019-01-01") -> pd.Series:
    """kind: 'secured/sofr' 또는 'unsecured/effr'. field: percentRate, volumeInBillions,
    percentPercentile99 등"""
    rows = _nyfed_rows(kind, start)
    s = pd.Series({r["effectiveDate"]: r.get(field) for r in rows})
    out = _clean(s)
    if out.empty:
        raise RuntimeError(f"NYFed {kind} {field} 빈 데이터")
    return out


# ---------------------------------------------------------------- 미 재무부 Fiscal Data
def treasury_tga_daily() -> pd.Series:
    url = ("https://api.fiscaldata.treasury.gov/services/api/fiscal_service/"
           "v1/accounting/dts/operating_cash_balance")
    params = {
        "fields": "record_date,account_type,open_today_bal,close_today_bal",
        "filter": "record_date:gte:2021-01-01",
        "sort": "-record_date",
        "page[size]": 10000,
    }
    rows = get(url, params=params).json()["data"]
    out = {}
    for r in rows:
        at = r.get("account_type", "")
        if "Treasury General Account" in at and "Closing" in at:
            v = r.get("open_today_bal") or r.get("close_today_bal")
            out[r["record_date"]] = v
        elif at.startswith("Treasury General Account (TGA) Opening"):
            pass
    s = _clean(pd.Series(out)) / 1000.0  # 백만달러 -> 십억달러
    if s.empty:
        raise RuntimeError("TGA 일간 데이터 없음")
    return s


def treasury_auctions(days: int = 730) -> list[dict]:
    """TreasuryDirect(최신 반영 빠름) → 실패 시 Fiscal Data."""
    try:
        return _treasurydirect_auctions(days)
    except Exception as e:  # noqa: BLE001
        print(f"TreasuryDirect 실패 → Fiscal Data: {str(e)[:80]}", flush=True)
        return _fiscal_auctions(days)


def _treasurydirect_auctions(days: int) -> list[dict]:
    out = []
    for typ in ("Note", "Bond"):
        rows = get("https://www.treasurydirect.gov/TA_WS/securities/auctioned",
                   params={"format": "json", "type": typ, "days": days}).json()
        for r in rows:
            def f(k):
                try:
                    return float(str(r.get(k)).replace(",", ""))
                except (TypeError, ValueError):
                    return None
            if f("bidToCoverRatio") is None:
                continue
            def fk(*words, exclude=()):
                for k in r:
                    kl = k.lower()
                    if all(w in kl for w in words) and not any(x in kl for x in exclude):
                        v = f(k)
                        if v:
                            return v
                return None
            pd_acc = f("primaryDealersCompetitiveParAwarded") or fk("dealer", "accepted")
            ind = f("indirectBiddersCompetitiveParAwarded") or fk("indirect", "accepted")
            dirc = f("directBiddersCompetitiveParAwarded") or fk("direct", "accepted", exclude=("indirect",))
            tic = sum(x for x in (pd_acc, ind, dirc) if x) or None  # 경쟁입찰 낙찰액(딜러+간접+직접)
            out.append({
                "date": str(next((r[k] for k in r if k.lower() == "auctiondate" and r[k]), "")
                            or next((r[k] for k in r if "auction" in k.lower() and "date" in k.lower() and r[k]), ""))[:10],
                "type": r.get("securityType"),
                "term": r.get("securityTerm"),
                "reopen": r.get("reopening"),
                "high_yield": f("highYield"),
                "btc": f("bidToCoverRatio"),
                "offering": f("offeringAmount"),
                "dealer_pct": round(pd_acc / tic * 100, 1) if pd_acc and tic else None,
                "indirect_pct": round(ind / tic * 100, 1) if ind and tic else None,
                "direct_pct": round(dirc / tic * 100, 1) if dirc and tic else None,
                "cusip": r.get("cusip"),
            })
    if not out or not out[0]["date"]:
        raise RuntimeError(f"TreasuryDirect 입찰 데이터 형식 이상: {list(rows[0].keys())[:30] if rows else '빈 응답'}")
    return sorted(out, key=lambda x: x["date"], reverse=True)


def _fiscal_auctions(days: int = 730) -> list[dict]:
    url = ("https://api.fiscaldata.treasury.gov/services/api/fiscal_service/"
           "v1/accounting/od/auctions_query")
    since = (date.today() - timedelta(days=days)).isoformat()
    params = {
        "filter": f"auction_date:gte:{since},security_type:in:(Note,Bond)",
        "sort": "-auction_date",
        "page[size]": 1000,
    }
    rows = get(url, params=params).json()["data"]
    out = []
    for r in rows:
        def f(k):
            try:
                return float(r.get(k))
            except (TypeError, ValueError):
                return None

        total = f("total_accepted")
        tic = f("comp_accepted") or total
        pd_acc, ind, dirc = f("primary_dealer_accepted"), f("indirect_bidder_accepted"), f("direct_bidder_accepted")
        if not r.get("high_yield"):
            continue
        out.append({
            "date": r.get("auction_date"),
            "type": r.get("security_type"),
            "term": r.get("security_term"),
            "reopen": r.get("reopening"),
            "high_yield": f("high_yield"),
            "btc": f("bid_to_cover_ratio"),
            "offering": f("offering_amt"),
            "dealer_pct": round(pd_acc / tic * 100, 1) if pd_acc and tic else None,
            "indirect_pct": round(ind / tic * 100, 1) if ind and tic else None,
            "direct_pct": round(dirc / tic * 100, 1) if dirc and tic else None,
            "cusip": r.get("cusip"),
        })
    if not out:
        raise RuntimeError("국채 입찰 데이터 없음")
    return out


# ---------------------------------------------------------------- 일본 재무성 JGB
def _mof_csv(url: str) -> pd.DataFrame:
    txt = get(url).content.decode("shift_jis", errors="replace")
    lines = txt.splitlines()
    hi = next(i for i, l in enumerate(lines) if l.lower().startswith("date"))
    df = pd.read_csv(io.StringIO("\n".join(lines[hi:])))
    df = df.rename(columns={df.columns[0]: "Date"})
    return df


def _mof_date(x: str):
    x = str(x).strip()
    m = re.match(r"([HRS])(\d+)\.(\d+)\.(\d+)", x)  # 和暦
    if m:
        era = {"S": 1925, "H": 1988, "R": 2018}[m.group(1)]
        return pd.Timestamp(era + int(m.group(2)), int(m.group(3)), int(m.group(4)))
    return pd.to_datetime(x, errors="coerce")


def jgb(tenor: str = "10Y") -> pd.Series:
    base = "https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate"
    frames = []
    for u in (f"{base}/historical/jgbcme_all.csv", f"{base}/jgbcme.csv"):
        try:
            frames.append(_mof_csv(u))
        except Exception:  # noqa: BLE001
            pass
    if not frames:
        raise RuntimeError("MOF JGB csv 실패")
    df = pd.concat(frames)
    df["Date"] = df["Date"].map(_mof_date)
    df = df.dropna(subset=["Date"]).set_index("Date")
    col = next(c for c in df.columns if c.strip().upper() == tenor.upper())
    s = _clean(df[col].replace("-", None))
    return s[s.index >= "2015-01-01"]


# ---------------------------------------------------------------- 일본은행 API
def boj(db: str, code: str, start: str = "201501") -> pd.Series:
    url = "https://www.stat-search.boj.or.jp/api/v1/getDataCode"
    js = get(url, params={"format": "json", "lang": "en", "db": db,
                          "code": code, "startDate": start}).json()
    dates, vals = [], []

    def walk(o):
        if isinstance(o, dict):
            d = o.get("SURVEY_DATES")
            v = o.get("VALUES")
            if isinstance(d, list) and isinstance(v, list) and len(d) == len(v):
                dates.extend(d)
                vals.extend(v)
            for x in o.values():
                walk(x)
        elif isinstance(o, list):
            for x in o:
                walk(x)

    walk(js)
    if not dates:
        raise RuntimeError(f"BOJ {db}/{code}: {str(js)[:200]}")

    def pdate(x):
        x = str(x)
        if len(x) == 8:
            return pd.to_datetime(x, format="%Y%m%d")
        if len(x) == 6:
            return pd.to_datetime(x, format="%Y%m") + pd.offsets.MonthEnd(0)
        return pd.to_datetime(x, errors="coerce")

    s = pd.Series(vals, index=[pdate(d) for d in dates])
    return _clean(s)


# ---------------------------------------------------------------- Stooq (유럽 국채 일간)
def stooq(symbol: str) -> pd.Series:
    r = get("https://stooq.com/q/d/l/", params={"s": symbol, "i": "d"})
    if "Date" not in r.text[:50]:
        raise RuntimeError(f"stooq {symbol}: {r.text[:80]}")
    df = pd.read_csv(io.StringIO(r.text))
    s = _clean(df.set_index("Date")["Close"])
    return s[s.index >= "2015-01-01"]


# ---------------------------------------------------------------- 분데스방크 (독일 10년)
def bundesbank(flow: str, key: str) -> pd.Series:
    url = f"https://api.statistiken.bundesbank.de/rest/data/{flow}/{key}"
    r = get(url, params={"format": "csv", "lang": "en", "startPeriod": "2015-01-01"},
            headers={"Accept": "text/csv"})
    lines = r.text.splitlines()
    rows = {}
    for l in lines:
        parts = l.replace('"', "").split(",")
        if len(parts) >= 2 and re.match(r"\d{4}-\d{2}-\d{2}$", parts[0]):
            rows[parts[0]] = parts[1]
    s = _clean(pd.Series(rows))
    if s.empty:
        raise RuntimeError(f"Bundesbank {key} 빈 데이터")
    return s


# ---------------------------------------------------------------- FINRA 마진 통계
@functools.lru_cache(maxsize=None)
def finra_margin() -> pd.DataFrame:
    try:
        return _finra_xlsx()
    except Exception as e1:  # noqa: BLE001
        try:
            return _finra_html()
        except Exception as e2:  # noqa: BLE001
            # FINRA는 GitHub 서버 접속을 막는다 → 수동 파일(manual/finra_margin.csv, 백만달러)
            df = pd.read_csv("manual/finra_margin.csv")
            out = pd.DataFrame({"debit": df["debit"], "cash": df["cash_credit"],
                                "margin_credit": df["margin_credit"]}) / 1000.0
            out.index = pd.to_datetime(df["month"] + "-01") + pd.offsets.MonthEnd(0)
            print(f"FINRA 자동 수집 실패({str(e1)[:40]} / {str(e2)[:40]}) → 수동 파일 사용", flush=True)
            return out.sort_index()


def _finra_html() -> pd.DataFrame:
    url = "https://www.finra.org/rules-guidance/key-topics/margin-accounts/margin-statistics"
    r = get(url, headers={"Accept": "text/html,application/xhtml+xml", "Accept-Language": "en-US,en;q=0.9"}, tries=2)
    tables = pd.read_html(io.StringIO(r.text))
    t = next(t for t in tables if any("debit" in str(c).lower() for c in t.columns))
    cols = list(t.columns)
    debit = next(c for c in cols if "debit" in str(c).lower())
    cash = next(c for c in cols if "cash" in str(c).lower())
    marg = next(c for c in cols if "credit" in str(c).lower() and "margin" in str(c).lower())
    num = lambda x: pd.to_numeric(t[x].astype(str).str.replace(",", "").str.replace("$", ""), errors="coerce")
    out = pd.DataFrame({"debit": num(debit), "cash": num(cash), "margin_credit": num(marg)})
    out.index = pd.to_datetime(t[cols[0]].astype(str), format="%b-%y", errors="coerce") + pd.offsets.MonthEnd(0)
    out = out[out.index.notna()].sort_index() / 1000.0
    if out.empty:
        raise RuntimeError("표 파싱 실패")
    return out


def _finra_xlsx() -> pd.DataFrame:
    url = "https://www.finra.org/sites/default/files/2021-03/margin-statistics.xlsx"
    hdr = {"Accept": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet,*/*;q=0.8",
           "Accept-Language": "en-US,en;q=0.9",
           "Referer": "https://www.finra.org/rules-guidance/key-topics/margin-accounts/margin-statistics"}
    content = get(url, headers=hdr, tries=2).content
    raw = pd.read_excel(io.BytesIO(content), header=None)
    hi = next(i for i in range(15) if raw.iloc[i].astype(str).str.contains("Debit", case=False).any())
    df = pd.read_excel(io.BytesIO(content), header=hi)
    cols = {c: str(c) for c in df.columns}
    datec = df.columns[0]
    debit = next(c for c in df.columns if "debit" in cols[c].lower())
    cash = next(c for c in df.columns if "cash" in cols[c].lower())
    marg = next(c for c in df.columns if "credit" in cols[c].lower() and "margin" in cols[c].lower())
    d = pd.to_datetime(df[datec].astype(str).str.strip(), errors="coerce", format="mixed")
    out = pd.DataFrame({"debit": pd.to_numeric(df[debit], errors="coerce"),
                        "cash": pd.to_numeric(df[cash], errors="coerce"),
                        "margin_credit": pd.to_numeric(df[marg], errors="coerce")})
    out.index = d + pd.offsets.MonthEnd(0)
    out = out[out.index.notna()].dropna(how="all").sort_index()
    out = out[out.index >= "2010-01-01"] / 1000.0  # 백만달러 -> 십억달러
    if out.empty:
        raise RuntimeError("FINRA 파싱 실패")
    return out


# ---------------------------------------------------------------- CFTC COT (엔 포지션)
def cftc_net(code: str = "097741") -> pd.Series:
    url = "https://publicreporting.cftc.gov/resource/6dca-aqww.json"
    params = {"$where": f"cftc_contract_market_code='{code}' AND report_date_as_yyyy_mm_dd >= '2019-01-01'",
              "$order": "report_date_as_yyyy_mm_dd", "$limit": 5000}
    rows = get(url, params=params).json()
    s = pd.Series({r["report_date_as_yyyy_mm_dd"][:10]:
                   float(r["noncomm_positions_long_all"]) - float(r["noncomm_positions_short_all"])
                   for r in rows})
    s = _clean(s) / 1000.0  # 천 계약
    s.index = pd.to_datetime(s.index)
    print("[진단] CFTC 엔 최근 보고일:", [(i.strftime("%m-%d(%a)"), round(float(v), 1)) for i, v in s.tail(6).items()], flush=True)
    # 보고서는 화요일 기준 주 1회. 같은 주에 여러 값이 있으면 마지막 것만 쓴다
    s = s.groupby(s.index.to_period("W")).apply(lambda x: x.iloc[-1]).rename_axis("w")
    s.index = [pd.Timestamp(r.end_time).normalize() - pd.Timedelta(days=5) for r in s.index]  # 화요일
    if s.empty:
        raise RuntimeError("CFTC 빈 데이터")
    return s


# ---------------------------------------------------------------- SEC (CAPEX/부채)
_SEC_TICKERS = None


def _sec_cik(ticker: str) -> int:
    global _SEC_TICKERS
    if _SEC_TICKERS is None:
        js = get("https://www.sec.gov/files/company_tickers.json",
                 headers={"User-Agent": UA}).json()
        _SEC_TICKERS = {v["ticker"].upper(): int(v["cik_str"]) for v in js.values()}
    return _SEC_TICKERS[ticker.upper()]


CAPEX_TAGS = [
    ("us-gaap", "PaymentsToAcquirePropertyPlantAndEquipment"),
    ("us-gaap", "PaymentsToAcquireProductiveAssets"),
    ("us-gaap", "PaymentsForProceedsFromProductiveAssets"),
    ("us-gaap", "PaymentsToAcquireOtherPropertyPlantAndEquipment"),
    ("ifrs-full", "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities"),
    ("ifrs-full", "PurchaseOfPropertyPlantAndEquipment"),
]
DEBT_TAGS = [
    ("us-gaap", "LongTermDebt"),
    ("us-gaap", "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities"),
    ("us-gaap", "DebtLongtermAndShorttermCombinedAmount"),
    ("us-gaap", "LongTermDebtNoncurrent"),
    ("us-gaap", "LongTermDebtAndCapitalLeaseObligations"),
    ("us-gaap", "DebtInstrumentCarryingAmount"),
    ("ifrs-full", "Borrowings"),
    ("ifrs-full", "NoncurrentPortionOfNoncurrentBorrowings"),
]


def _facts(cik: int):
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
    return get(url, headers={"User-Agent": UA}).json()["facts"]


def _usd(fact):
    units = fact.get("units", {})
    return units.get("USD") or next(iter(units.values()), [])


def _quarterly_flow(entries) -> pd.Series:
    """YTD로 공시된 현금흐름 값을 분기값으로 변환."""
    rows = []
    for e in entries:
        if "start" not in e:
            continue
        s, en = pd.Timestamp(e["start"]), pd.Timestamp(e["end"])
        rows.append((s, en, (en - s).days, float(e["val"]), e.get("filed", "")))
    if not rows:
        return pd.Series(dtype=float)
    df = pd.DataFrame(rows, columns=["start", "end", "dur", "val", "filed"])
    df = df.sort_values("filed").drop_duplicates(["start", "end"], keep="last")
    q = {}
    for _, r in df[(df.dur >= 80) & (df.dur <= 100)].iterrows():
        q[r.end] = r.val
    for start, g in df.groupby("start"):
        g = g.sort_values("end")
        prev = None
        for _, r in g.iterrows():
            if prev is not None and r.end not in q:
                d = (r.end - prev.end).days
                if 80 <= d <= 100:
                    q[r.end] = r.val - prev.val
            prev = r
    if not q:
        return pd.Series(dtype=float)
    s = pd.Series(q).sort_index()
    s.index = pd.to_datetime(s.index)
    return s[s.index >= "2019-01-01"] / 1e9


def _instant(entries) -> pd.Series:
    rows = {}
    for e in sorted(entries, key=lambda x: x.get("filed", "")):
        if "start" in e:
            continue
        rows[pd.Timestamp(e["end"])] = float(e["val"])
    if not rows:
        return pd.Series(dtype=float)
    s = pd.Series(rows).sort_index()
    return s[s.index >= "2019-01-01"] / 1e9


def sec_fundamentals(ticker: str) -> dict:
    facts = _facts(_sec_cik(ticker))
    out = {}
    best = None
    for ns, tag in CAPEX_TAGS:
        f = facts.get(ns, {}).get(tag)
        if not f:
            continue
        s = _quarterly_flow(_usd(f))
        if s.empty:
            continue
        if best is None or s.index.max() > best.index.max():
            best = s
    if best is not None:
        out["capex_q"] = best
    # 부채: 태그마다 보고 방식이 달라(총액 / 유동분만 / 비유동분만) 분기마다 값이 뒤섞이는 문제가 있었다.
    # 후보 = 각 태그 단독 + (비유동 + 유동 합산). 가장 최신 분기를 가진 후보들 중 '값이 가장 큰 것'(= 총부채)을 고른다.
    cands = {}
    for ns, tag in DEBT_TAGS:
        f = facts.get(ns, {}).get(tag)
        if not f:
            continue
        s_ = _instant(_usd(f))
        if not s_.empty:
            cands[tag] = s_
    for cur_tag in ("LongTermDebtCurrent", "DebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent"):
        nc, cu = cands.get("LongTermDebtNoncurrent"), facts.get("us-gaap", {}).get(cur_tag)
        if nc is not None and cu:
            c_ = _instant(_usd(cu))
            if not c_.empty:
                tot = nc.add(c_.reindex(nc.index), fill_value=0).dropna()  # 비유동 + (같은 날짜의) 유동분
                if not tot.empty:
                    cands["합산:" + cur_tag] = tot
                break
    best = None
    if cands:
        latest = max(c.index.max() for c in cands.values())
        # DebtInstrumentCarryingAmount는 개별 채권 하나의 장부가일 수 있어(예: 오라클 10$bn) 총부채 후보가 있으면 제외한다
        pool = {k: c for k, c in cands.items() if k != "DebtInstrumentCarryingAmount"} or cands
        latest = max(c.index.max() for c in pool.values())
        near = {k: c for k, c in pool.items() if (latest - c.index.max()).days <= 100}
        pick = max(near, key=lambda k: float(near[k].iloc[-1]))
        best = cands[pick]
        # 가장 최신인 값이 DebtInstrumentCarryingAmount뿐이고(100일 넘게 앞섬) 기존 선택보다 크면 총부채 갱신본으로 본다
        # (오라클처럼 개별 채권값 10$bn은 기존 129.5$bn보다 작아 걸러짐, 코어위브 47.5 > 24.9는 채택)
        dic = cands.get("DebtInstrumentCarryingAmount")
        if dic is not None and pick != "DebtInstrumentCarryingAmount" \
                and (dic.index.max() - best.index.max()).days > 100 \
                and float(dic.iloc[-1]) >= float(best.iloc[-1]):
            pick, best = "DebtInstrumentCarryingAmount", dic
        print(f"    (SEC {ticker} 부채 태그: {pick} 최근 {float(best.iloc[-1]):.1f}$bn, 후보 { {k: f'{float(v.iloc[-1]):.1f}@{v.index[-1].date()}' for k, v in cands.items()} })", flush=True)
    if best is not None:
        out["debt"] = best
    if not out:
        raise RuntimeError(f"SEC {ticker} 태그 없음")
    return out


# ---------------------------------------------------------------- 뉴스 (Google News RSS)
def google_news(query: str, lang: str = "en", days: int = 30, n: int = 8) -> list[dict]:
    q = f"{query} when:{days}d"
    if lang == "ko":
        url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=ko&gl=KR&ceid=KR:ko"
    else:
        url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-US&gl=US&ceid=US:en"
    return rss(url, n)


def rss(url: str, n: int = 10) -> list[dict]:
    r = get(url)
    root = ET.fromstring(r.content)
    items = []
    for it in root.iter():
        tag = it.tag.split("}")[-1]
        if tag not in ("item", "entry"):
            continue
        def t(name):
            for c in it:
                if c.tag.split("}")[-1] == name:
                    return (c.text or "").strip() or c.attrib.get("href", "")
            return ""
        title = t("title")
        link = t("link")
        pub = t("pubDate") or t("updated") or t("published") or t("date")
        try:
            d = parsedate_to_datetime(pub).date().isoformat()
        except Exception:  # noqa: BLE001
            d = pub[:10]
        src = t("source")
        desc = re.sub(r"<[^>]+>", " ", t("description") or t("summary"))
        desc = re.sub(r"\s+", " ", desc).strip()[:400]
        items.append({"title": title, "link": link, "date": d, "source": src, "desc": desc})
        if len(items) >= n:
            break
    return items


# ---------------------------------------------------------------- 헤드라인 숫자 추출 (ISM, Manheim)
def headline_values(query: str, pattern: str, days: int = 400) -> dict:
    """뉴스 제목/요약에서 '월 + 수치'를 뽑아 {YYYY-MM: 값}. 누적 저장용."""
    items = google_news(query, days=days, n=60)
    months = {m: i for i, m in enumerate(
        ["january", "february", "march", "april", "may", "june", "july", "august",
         "september", "october", "november", "december"], 1)}
    out = {}
    for it in items:
        text = f"{it['title']} {it['desc']}"
        m = re.search(pattern, text, flags=re.I)
        if not m:
            continue
        val = float(m.group("v"))
        mm = re.search(r"(January|February|March|April|May|June|July|August|September|"
                       r"October|November|December)\b(?:\s+(20\d\d))?", text)
        if mm:
            mon = months[mm.group(1).lower()]
            if mm.group(2):
                yr = int(mm.group(2))
            else:
                pub = pd.Timestamp(it["date"]) if it["date"] else pd.Timestamp.today()
                yr = pub.year if mon <= pub.month else pub.year - 1
            key = f"{yr}-{mon:02d}"
        else:
            try:
                pub = pd.Timestamp(it["date"]) - pd.offsets.MonthBegin(1)
                key = pub.strftime("%Y-%m")
            except Exception:  # noqa: BLE001
                continue
        out.setdefault(key, val)
    return out


# ---------------------------------------------------------------- ISM 보고서 페이지
def ism_report() -> dict:
    """ismworld.org 월별 보고서(제조업·서비스업)에서 PMI와 세부지수 추출. 최근 3개월 시도."""
    out = {k: {} for k in ("ism", "ism_prices", "ism_new_orders", "ism_production", "ism_employment",
                           "ism_services", "ism_services_new_orders", "ism_services_employment",
                           "ism_services_prices")}
    months = ["january", "february", "march", "april", "may", "june", "july", "august",
              "september", "october", "november", "december"]
    today = pd.Timestamp.today()
    errs = []

    def sub(txt, name):
        m = re.search(name + r" Index[^0-9.]{0,60}?(\d{2}\.\d) percent", txt)
        return float(m.group(1)) if m and 25 <= float(m.group(1)) <= 85 else None

    for back in range(1, 4):
        d = today - pd.DateOffset(months=back)
        mon = months[d.month - 1]
        for kind, bases in (("pmi", ("ism-report-on-business/pmi", "ism-pmi-reports/pmi")),
                            ("services", ("ism-report-on-business/services", "ism-pmi-reports/services"))):
            txt = None
            for base in bases:
                url = f"https://www.ismworld.org/supply-management-news-and-reports/reports/{base}/{mon}/"
                try:
                    t = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", get(url, tries=2).text))
                    if re.search(r"(January|February|March|April|May|June|July|August|September|October|"
                                 r"November|December) (20\d\d) ISM", t):
                        txt = t
                        break
                except Exception as e:  # noqa: BLE001
                    errs.append(str(e)[:60])
            if not txt:
                continue
            my = re.search(r"(January|February|March|April|May|June|July|August|September|October|"
                           r"November|December) (20\d\d) ISM", txt)
            key = f"{my.group(2)}-{months.index(my.group(1).lower()) + 1:02d}"
            if kind == "pmi":
                m1 = re.search(r"Manufacturing PMI®? (?:registered|at) (\d{2}\.\d) percent", txt)
                if m1:
                    out["ism"][key] = float(m1.group(1))
                for name, k in (("Prices", "ism_prices"), ("New Orders", "ism_new_orders"),
                                ("Production", "ism_production"), ("Employment", "ism_employment")):
                    v = sub(txt, name)
                    if v is not None:
                        out[k][key] = v
            else:
                m1 = re.search(r"Services PMI®? (?:registered|at) (\d{2}\.\d) percent", txt)
                if m1:
                    out["ism_services"][key] = float(m1.group(1))
                for name, k in (("Prices", "ism_services_prices"), ("New Orders", "ism_services_new_orders"),
                                ("Employment", "ism_services_employment")):
                    v = sub(txt, name)
                    if v is not None:
                        out[k][key] = v
    if not any(out.values()):
        raise RuntimeError("ISM 페이지 추출 실패: " + "; ".join(errs))
    return out


def ecos_find(table_words: list[str], item_word: str, cycle: str = "M") -> pd.Series:
    """ECOS 통계표 이름에 table_words가 모두 들어가고 항목 이름에 item_word가 있는 시리즈를 찾는다."""
    if not ECOS_KEY:
        raise RuntimeError("ECOS_API_KEY 없음")
    js = get(f"https://ecos.bok.or.kr/api/StatisticTableList/{ECOS_KEY}/json/kr/1/10000").json()
    rows = js.get("StatisticTableList", {}).get("row", [])
    cands = [r for r in rows if r.get("SRCH_YN") == "Y"
             and all(w in r.get("STAT_NAME", "") for w in table_words)]
    tried = []
    for r in cands:
        stat = r["STAT_CODE"]
        for it in _ecos_items(stat):
            if item_word in it.get("ITEM_NAME", "") and it.get("CYCLE") == cycle:
                tried.append(f"{stat}:{r['STAT_NAME']}/{it['ITEM_NAME']}")
                try:
                    s = ecos(stat, cycle, it["ITEM_CODE"])
                    tried[-1] += f" (n={len(s)}, 최신 {s.index[-1].date() if len(s) else '-'})"
                    if len(s) > 12 and s.index[-1] > pd.Timestamp.today() - pd.Timedelta(days=200):
                        print(f"ECOS 검색 사용: {tried[-1]}", flush=True)
                        if stat == "901Y055":
                            try:
                                print("[진단] 901Y055 메타:", str(get(f"https://ecos.bok.or.kr/api/StatisticMeta/{ECOS_KEY}/json/kr/1/50/{stat}").json())[:900], flush=True)
                            except Exception as e:  # noqa: BLE001
                                print("[진단] 메타 조회 실패", str(e)[:80], flush=True)  # 단위·시장 구분 확인용: 이 통계표의 월간 항목 목록
                            print("[진단] 901Y055 항목:", [(x['ITEM_CODE'], x['ITEM_NAME'], x.get('UNIT_NAME', '')) for x in _ecos_items(stat) if x.get('CYCLE') == cycle][:40], flush=True)
                        return s
                except Exception as e:  # noqa: BLE001
                    tried[-1] += f" (오류 {str(e)[:60]})"
    raise RuntimeError(f"ECOS 검색 실패 {table_words}/{item_word}: 후보 {[(c['STAT_CODE'], c['STAT_NAME']) for c in cands][:12]} 시도 {tried[:8]}")


def nbs_ppi() -> pd.Series:
    """중국 국가통계국: 공업생산자출고가격지수(전년동월=100) → 전년비(%)."""
    import json as _json
    params = {
        "m": "QueryData", "dbcode": "hgyd", "rowcode": "zb", "colcode": "sj", "wds": "[]",
        "dfwds": _json.dumps([{"wdcode": "zb", "valuecode": "A010801"},
                              {"wdcode": "sj", "valuecode": "LAST60"}]),
        "k1": str(int(time.time() * 1000)),
    }
    r = get("https://data.stats.gov.cn/english/easyquery.htm", params=params, tries=2,
            headers={"Referer": "https://data.stats.gov.cn/english/easyquery.htm?cn=A01"})
    js = r.json()
    nodes = js.get("returndata", {}).get("datanodes", [])
    out = {}
    for n in nodes:
        d = n.get("data", {})
        if not d.get("hasdata"):
            continue
        wd = {w["wdcode"]: w["valuecode"] for w in n.get("wds", [])}
        if not wd.get("zb", "").startswith("A01080101"):
            continue
        t = wd.get("sj")
        if t and len(t) == 6:
            out[pd.Timestamp(int(t[:4]), int(t[4:]), 1) + pd.offsets.MonthEnd(0)] = float(d["data"]) - 100
    s = pd.Series(out).sort_index()
    if s.empty:
        raise RuntimeError(f"NBS PPI 비어 있음: {str(js)[:150]}")
    return s


# ---------------------------------------------------------------- 맨하임 중고차 지수 (Cox Automotive)
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december"]


def _cox_pages(d: pd.Timestamp):
    slug = f"manheim-used-vehicle-value-index-{_MONTHS[d.month - 1]}-{d.year}-trends/"
    for sec in ("insights", "market-insights", "insights-hub"):
        yield f"https://www.coxautoinc.com/{sec}/{slug}"


def _cox_xlsx(html: str) -> dict:
    links = re.findall(r'href="([^"]+\.xlsx?)"', html, flags=re.I)
    for u in links:
        if u.startswith("/"):
            u = "https://www.coxautoinc.com" + u
        if not u.startswith("https://"):
            continue
        try:
            raw = pd.read_excel(io.BytesIO(get(u, tries=1).content), header=None)
        except Exception:  # noqa: BLE001
            continue
        out = {}
        for _, row in raw.iterrows():
            dt = pd.to_datetime(row.iloc[0], errors="coerce")
            if pd.isna(dt):
                continue
            for v in row.iloc[1:]:
                try:
                    x = float(v)
                except (TypeError, ValueError):
                    continue
                if 80 <= x <= 300:
                    out[dt.strftime("%Y-%m")] = round(x, 1)
                    break
        if len(out) > 24:
            return out
    return {}


def manheim(months_back: int = 3) -> dict:
    """Cox 보고서 페이지에서 월말 지수(예: 'in November was 207.0'). 엑셀 링크가 있으면 전체 이력."""
    out, errs = {}, []
    today = pd.Timestamp.today()
    for back in range(0, months_back + 1):
        d = today - pd.DateOffset(months=back)
        for url in _cox_pages(d):
            try:
                html = get(url, tries=1).text
            except Exception as e:  # noqa: BLE001
                errs.append(str(e)[:50])
                continue
            if back <= 1 and len(out) < 24:
                out.update({k: v for k, v in _cox_xlsx(html).items() if k not in out})
            txt = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))
            m = re.search(r"Value Index(?: \(MUVVI\))? in " + _MONTHS[d.month - 1].capitalize()
                          + r"[^.]{0,30}?(?:was|rose to|fell to|declined to|increased to|decreased to) "
                            r"(\d{3}\.\d)", txt)
            if m:
                out[f"{d.year}-{d.month:02d}"] = float(m.group(1))
                break
    if not out:
        raise RuntimeError("맨하임 추출 실패: " + "; ".join(errs[:4]))
    return out


# ---------------------------------------------------------------- Investing.com 경제지표 발표 이력
def investing_history(url: str) -> dict:
    """경제 캘린더 지표 페이지의 발표 이력 표 → {YYYY-MM(기준월): 실제치}."""
    html = get(url, tries=2, headers={"Accept": "text/html", "Accept-Language": "ko-KR,ko;q=0.9,en;q=0.8",
                                      "Referer": "https://kr.investing.com/economic-calendar/"}).text
    out = {}
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", html, flags=re.S):
        tds = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", td)).strip()
               for td in re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S)]
        if len(tds) < 3:
            continue
        m = re.search(r"(20\d\d)\D+(\d{1,2})\D+(\d{1,2})\D*\((\d{1,2})월\)", tds[0])
        if not m:
            continue
        rel_y, rel_m, ref_m = int(m.group(1)), int(m.group(2)), int(m.group(4))
        ref_y = rel_y if ref_m <= rel_m else rel_y - 1
        val = None
        for td in tds[1:]:
            mv = re.fullmatch(r"(-?\d+(?:\.\d+)?)%", td.replace(" ", ""))
            if mv:
                val = float(mv.group(1))
                break
        if val is not None:
            out[f"{ref_y}-{ref_m:02d}"] = val
    if not out:
        raise RuntimeError("Investing 표 추출 실패")
    return out


def softbank_cds_news() -> dict:
    """뉴스 헤드라인에서 소프트뱅크그룹 5년 CDS(bp)를 뽑아 {YYYY-MM-DD: 값}.
    기사에 적힌 시세 날짜('on December 5')가 있으면 그 날짜, 없으면 기사 날짜를 쓰고 주말은 직전 금요일로 당긴다.
    같은 값이 여러 날 반복 보도되면(재탕 기사) 가장 이른 날짜 하나만 남긴다."""
    mons = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july",
                                         "august", "september", "october", "november", "december"], 1)}
    found = []  # (date, value)
    for q in ("SoftBank 5-year CDS bps", "SoftBank credit default swap spread", "소프트뱅크 CDS 프리미엄"):
        try:
            items = google_news(q, lang="ko" if "소프트" in q else "en", days=60, n=40)
        except Exception:  # noqa: BLE001
            continue
        for it in items:
            text = f"{it['title']} {it['desc']}"
            if not re.search(r"soft\s?bank|소프트뱅크", text, re.I) or not re.search(r"CDS|credit default|부도", text, re.I):
                continue
            m = re.search(r"(\d{3}(?:\.\d+)?)\s?(?:bps|basis points|bp\b|베이시스)", text, re.I)
            if not m or not it.get("date"):
                continue
            v = float(m.group(1))
            if not 50 <= v <= 1500:
                continue
            pub = pd.Timestamp(it["date"]).tz_localize(None) if pd.Timestamp(it["date"]).tzinfo else pd.Timestamp(it["date"])
            d = pub.normalize()
            mm = re.search(r"\bon\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})\b", text, re.I)
            if mm:
                try:
                    cand = pd.Timestamp(year=pub.year, month=mons[mm.group(1).lower()], day=int(mm.group(2)))
                    if cand > pub:
                        cand = cand.replace(year=pub.year - 1)
                    if 0 <= (pub - cand).days <= 10:
                        d = cand
                except Exception:  # noqa: BLE001
                    pass
            while d.weekday() >= 5:
                d -= pd.Timedelta(days=1)
            found.append((d, v))
    out = {}
    for d, v in sorted(found):
        if any(abs(v - ov) < 0.5 and 0 < (d - pd.Timestamp(od)).days <= 14 for od, ov in out.items()):
            continue  # 같은 값의 재탕 기사
        out.setdefault(d.strftime("%Y-%m-%d"), v)
    return out


def softbank_cds_dtcc() -> pd.Series:
    """charts.allofthesewords.com: DTCC 공개 CDS 체결 자료로 계산한 소프트뱅크 5년 CDS(bp).
    보도된 수준(reported_bp)이 있으면 그 값, 없으면 모델 추정 상단(model_upper_bp)을 쓴다. 체결 건수가 1~3건으로 적은 날이 많다."""
    r = get("https://charts.allofthesewords.com/softbank-cds-data.csv", tries=2)
    df = pd.read_csv(io.StringIO(r.text), parse_dates=["date"])
    v = df["reported_bp"].where(df["reported_bp"].notna(), df["model_upper_bp"])
    s = pd.Series(v.values, index=df["date"]).dropna().astype(float)
    if len(s) < 20:
        raise RuntimeError("소프트뱅크 CDS CSV 행 부족")
    return _clean(s)


_MONTHS_EN = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]


def parse_china_ppi_items(items) -> dict:
    """뉴스 제목·요약에서 중국 PPI(전년동월비, %)를 뽑아 {YYYY-MM: 값}.
    국가통계국은 다음 달 9~10일쯤 발표하므로, 기사 날짜가 해당 월말 +5~25일 안일 때만 쓴다(재탕·전망 기사 제외).
    '예상(expected/forecast)'이 낀 문장은 제외하고, 같은 월에 값이 둘 이상이면 가장 많이 보도된 값(동률이면 버림)을 쓴다."""
    from collections import Counter
    found: dict[str, list] = {}
    for it in items:
        text = f"{it.get('title','')}. {it.get('desc','')}"
        if not it.get("date") or not re.search(r"\bPPI\b|producer price|factory[- ]gate|생산자물가|出厂价格", text, re.I):
            continue
        if not re.search(r"china|chinese|중국|中国", text, re.I):
            continue
        pub = pd.Timestamp(it["date"])
        pub = (pub.tz_localize(None) if pub.tzinfo is None else pub.tz_convert(None)).normalize()
        for sent in re.split(r"(?<=[.;!?])\s+|\s[-–|]\s", text):
            if not re.search(r"\bPPI\b|producer price|factory[- ]gate|생산자물가", sent, re.I):
                continue
            if re.search(r"expect|forecast|poll|consensus|예상|전망|estimate", sent, re.I):
                continue
            mv = re.search(r"(rose|rise[sn]?|up|increased?|grew|jumped|climbed|accelerated|fell|falls?|declined?|dropped|down|contracted|"
                           r"상승|올랐|하락|떨어)\D{0,25}?(\d+(?:\.\d+)?)\s?(?:%|percent|퍼센트)", sent, re.I)
            if not mv:
                mv2 = re.search(r"(\d+(?:\.\d+)?)\s?(?:%|percent)\s+(?:y/y|yoy|year[- ]on[- ]year|from a year)", sent, re.I)
                if not mv2:
                    continue
                num, sign = float(mv2.group(1)), 1
                if re.search(r"fell|declin|drop|down|deflation|하락|떨어", sent, re.I):
                    sign = -1
            else:
                num = float(mv.group(2))
                sign = -1 if re.search(r"fell|fall|declin|drop|down|contract|하락|떨어", mv.group(1), re.I) else 1
            if not re.search(r"y/y|yoy|year[- ]on[- ]year|from a year|annual|전년|YoY", text, re.I):
                continue
            if not -15 <= sign * num <= 25:
                continue
            ref = None
            for i, mn in enumerate(_MONTHS_EN, 1):
                if re.search(rf"\b{mn[:3]}[a-z]*\b", sent if re.search(rf"\b{mn[:3]}[a-z]*\b", sent, re.I) else "", re.I):
                    ref = i
                    break
            if ref is None:
                m = re.search(r"(\d{1,2})월", sent)
                ref = int(m.group(1)) if m else None
            if ref is None:
                ref = (pub - pd.Timedelta(days=15)).month  # 월 표기가 없으면 발표 직전 달로 간주
            year = pub.year if ref <= pub.month else pub.year - 1
            end = pd.Timestamp(year=year, month=ref, day=1) + pd.offsets.MonthEnd(0)
            if not 5 <= (pub - end).days <= 25:
                continue
            found.setdefault(f"{year}-{ref:02d}", []).append(round(sign * num, 1))
            break
    out = {}
    for k, vs in found.items():
        c = Counter(vs).most_common()
        if len(c) == 1 or c[0][1] > c[1][1]:
            out[k] = c[0][0]
    return dict(sorted(out.items()))


def china_ppi_news() -> dict:
    items = []
    for q, lang in (("China producer price index year-on-year National Bureau of Statistics", "en"),
                    ("China PPI factory-gate prices", "en"),
                    ("중국 생산자물가 PPI 전년 대비", "ko")):
        try:
            items += google_news(q, lang=lang, days=45, n=40)
        except Exception:  # noqa: BLE001
            continue
    res = parse_china_ppi_items(items)
    print(f"    중국 PPI 뉴스: 기사 {len(items)}건 → {res}", flush=True)
    return res


_TSY_CACHE: dict = {}


def treasury_df(kind: str = "nominal") -> pd.DataFrame:
    """미 재무부 일별 수익률곡선(공식 원천). FRED보다 하루쯤 먼저 갱신된다. 컬럼: '3 Mo','2 Yr','5 Yr','10 Yr','30 Yr' 등."""
    if kind in _TSY_CACHE:
        return _TSY_CACHE[kind]
    typ = "daily_treasury_yield_curve" if kind == "nominal" else "daily_treasury_real_yield_curve"
    frames = []
    for yr in (pd.Timestamp.today().year - 1, pd.Timestamp.today().year):
        r = get("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
                f"{yr}/all", params={"type": typ, "field_tdr_date_value": yr, "page": "", "_format": "csv"}, timeout=30, tries=2)
        df = pd.read_csv(io.StringIO(r.text))
        df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
        frames.append(df.set_index("Date"))
    out = pd.concat(frames).sort_index()
    out = out[~out.index.duplicated(keep="last")].apply(pd.to_numeric, errors="coerce")
    print(f"[진단] 재무부 {kind} 곡선: 마지막 {out.index[-1].date()} | " +
          ", ".join(f"{c}={out[c].iloc[-1]}" for c in list(out.columns)[:20] if c in ("3 Mo", "2 Yr", "5 Yr", "10 Yr", "30 Yr")), flush=True)
    _TSY_CACHE[kind] = out
    return out


def treasury_col(col: str, kind: str = "nominal", minus: str | None = None) -> pd.Series:
    df = treasury_df(kind)
    s = df[col] - df[minus] if minus else df[col]
    return _clean(s)

