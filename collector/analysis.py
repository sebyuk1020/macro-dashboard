"""요약표, 경기순환 위치, 규칙 기반 해석."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

DIFF_UNITS = {"%", "%p", "bp", "% YoY", "pt"}


def _at(s: pd.Series, when: pd.Timestamp, max_gap_days: int = 120):
    """when 시점(또는 그 직전) 값. 자료가 비어 있는 구간이면 None."""
    x = s[s.index <= when]
    if x.empty or (when - x.index[-1]).days > max_gap_days:
        return None
    return float(x.iloc[-1])


def summarize(meta: dict, s: pd.Series) -> dict:
    s = s.dropna()
    if s.empty:
        return {}
    last_d = s.index[-1]
    last = float(s.iloc[-1])
    mode = "diff" if (meta["unit"] in DIFF_UNITS or meta.get("chg") == "diff") else "pct"
    out = {"last": last, "date": last_d.strftime("%Y-%m-%d"), "mode": mode}
    for key, days in (("w1", 7), ("m1", 30), ("m3", 91), ("y1", 365)):
        if meta["freq"] in ("M", "Q") and key == "w1":
            out[key] = None
            continue
        if meta["freq"] in ("M", "Q") and key == "m1":
            ok = len(s) > 1 and (s.index[-1] - s.index[-2]).days <= (100 if meta["freq"] == "Q" else 45)
            prev = float(s.iloc[-2]) if ok else None
        else:
            prev = _at(s, last_d - pd.Timedelta(days=days))
        if prev is None:
            out[key] = None
        elif mode == "diff":
            mult = 1
            out[key] = (last - prev) * mult
        else:
            out[key] = (last / prev - 1) * 100 if prev else None
    w = s[s.index >= last_d - pd.Timedelta(days=365 * 3)]
    out["pct3y"] = float((w < last).mean() * 100) if len(w) > 10 else None
    out["pct_all"] = float((s < last).mean() * 100) if len(s) > 60 else None
    out["n_all"] = int(len(s))
    out["min3y"] = float(w.min()) if len(w) else None
    out["max3y"] = float(w.max()) if len(w) else None
    # 신호
    sig = "중립"
    r, p = meta.get("risk", 0), out["pct3y"]
    if p is not None and r:
        hot = p if r > 0 else 100 - p
        if hot >= 95:
            sig = "경고"
        elif hot >= 80:
            sig = "주의"
        elif hot <= 20:
            sig = "안정"
    elif p is not None and not r:
        # 위험 방향이 없는 지표(환율·정책금리 수준 등): 좋다/나쁘다는 판단 없이 역사적 위치만 표시
        if p >= 90:
            sig = "고점권"
        elif p <= 10:
            sig = "저점권"
    out["signal"] = sig
    stale_days = {"D": 7, "W": 16, "M": 75, "Q": 150}[meta["freq"]]
    out["stale"] = bool((pd.Timestamp.today() - last_d).days > stale_days)
    return out


# ---------------------------------------------------------------- 경기순환
def _monthly(s: pd.Series) -> pd.Series:
    return s.resample("ME").last().dropna()


def _z(s: pd.Series) -> pd.Series:
    s = s.dropna()
    base = s[(s.index < "2020-03-01") | (s.index > "2021-06-30")]  # 코로나 왜곡 제외
    sd = base.std()
    if not sd or math.isnan(sd):
        return s * 0
    return ((s - base.mean()) / sd).clip(-3, 3)


PHASES = {
    "확장": "성장 수준이 평균 이상이고 계속 개선되는 국면",
    "둔화": "성장 수준은 평균 이상이지만 모멘텀이 꺾인 국면(후기 사이클)",
    "수축": "성장 수준이 평균 아래이고 계속 악화되는 국면",
    "회복": "성장 수준은 평균 아래지만 바닥을 지나 개선되는 국면",
}


def phase_series(g: pd.Series, mom: pd.Series, band: float = 0.1) -> pd.Series:
    """경계 완충(히스테리시스): 수준·모멘텀이 0에서 ±band 이상 벗어나야 국면이 바뀐다."""
    out, lvl_pos, mom_pos = [], None, None
    for dt in g.index:
        lv, mm = g[dt], mom.get(dt)
        if pd.isna(mm):
            out.append(None); continue
        if lvl_pos is None:
            lvl_pos, mom_pos = lv >= 0, mm >= 0
        if lv >= band: lvl_pos = True
        elif lv <= -band: lvl_pos = False
        if mm >= band: mom_pos = True
        elif mm <= -band: mom_pos = False
        out.append(phase_of(1 if lvl_pos else -1, 1 if mom_pos else -1))
    return pd.Series(out, index=g.index)


def phase_of(level, mom):
    if level >= 0:
        return "확장" if mom >= 0 else "둔화"
    return "회복" if mom >= 0 else "수축"


def cycle(d: dict[str, pd.Series]) -> dict:
    comps = {}

    def add(key, label, series, sign=1, tf=None):
        if key not in d:
            return
        s = _monthly(d[key])
        if tf == "chg6":
            s = s - s.shift(6)
        if tf == "yoy":
            s = s.pct_change(12) * 100
        s = s.dropna()
        if key == "ism" and len(s) < 60:
            # 이력이 짧아 자체 평균이 무의미 → 장기 평균(약 52)·표준편차(약 5) 고정 기준
            comps[key] = (label, sign * ((s - 52.0) / 5.0).clip(-3, 3))
        else:
            comps[key] = (label, sign * _z(s))

    add("cfnai", "시카고연은 활동지수", None)
    add("ism", "ISM 제조업", None)
    add("philly", "필라델피아 연은", None)
    add("empire", "뉴욕 연은", None)
    add("real_retail", "실질 소매판매", None)
    add("unrate", "실업률 6개월 변화(역)", None, sign=-1, tf="chg6")
    add("claims", "실업수당 청구 전년비(역)", None, sign=-1, tf="yoy")
    add("t10y3m", "장단기 금리차(10Y-3M)", None)

    if not comps:
        return {}
    df = pd.concat({k: v[1] for k, v in comps.items()}, axis=1)
    df = df[df.index >= "2016-01-01"].ffill(limit=2)
    g = df.mean(axis=1, skipna=True).dropna()
    g = g.rolling(2, min_periods=1).mean()  # 노이즈 완화
    mom = g - g.shift(3)
    trail = []
    for dt in g.index[-18:]:
        if pd.isna(mom.get(dt)):
            continue
        trail.append({"date": dt.strftime("%Y-%m"), "level": round(float(g[dt]), 3),
                      "mom": round(float(mom[dt]), 3)})
    lv, mm = float(g.iloc[-1]), float(mom.iloc[-1])
    us_phase = phase_series(g, mom).iloc[-1]
    latest_comp = []
    for k, (label, z) in comps.items():
        z = z.dropna()
        if z.empty:
            continue
        latest_comp.append({"id": k, "label": label, "z": round(float(z.iloc[-1]), 2),
                            "date": z.index[-1].strftime("%Y-%m")})
    out = {"us": {"phase": us_phase, "desc": PHASES[us_phase], "level": round(lv, 3),
                  "mom": round(mm, 3), "trail": trail, "components": latest_comp}}

    # 한국: 선행지수 순환변동치
    if "kr_cli" in d:
        k = _monthly(d["kr_cli"]).dropna()
        if len(k) > 6:
            kl = k - 100
            km = k - k.shift(3)
            ktrail = [{"date": dt.strftime("%Y-%m"), "level": round(float(kl[dt]), 2),
                       "mom": round(float(km[dt]), 2)} for dt in k.index[-18:] if not pd.isna(km.get(dt))]
            kp = phase_series(kl, km, band=0.15).iloc[-1]
            # 연속 상승/하락 개월 수
            dif = k.diff().dropna()
            run, sign = 0, np.sign(dif.iloc[-1])
            for v in dif.iloc[::-1]:
                if np.sign(v) == sign and v != 0:
                    run += 1
                else:
                    break
            out["kr"] = {"phase": kp, "desc": PHASES[kp], "level": round(float(k.iloc[-1]), 1),
                         "mom": round(float(km.iloc[-1]), 2), "trail": ktrail,
                         "run": int(run), "run_dir": "상승" if sign > 0 else "하락",
                         "date": k.index[-1].strftime("%Y-%m")}

    # 미국 선행지수 대응물(참고)
    ref = {}
    if "oecd_cli_us" in d:
        c = _monthly(d["oecd_cli_us"]).dropna()
        if len(c) > 4:
            ref["oecd_cli"] = {"level": round(float(c.iloc[-1]), 2), "mom": round(float(c.iloc[-1] - c.iloc[-4]), 2),
                               "date": c.index[-1].strftime("%Y-%m"),
                               "phase": phase_of(float(c.iloc[-1]) - 100, float(c.iloc[-1] - c.iloc[-4]))}
    if "recpro" in d:
        c = d["recpro"].dropna()
        if len(c):
            ref["recpro"] = {"value": round(float(c.iloc[-1]), 2), "date": c.index[-1].strftime("%Y-%m")}
    if ref:
        out["us_ref"] = ref

    # 금융 스트레스(일간 기준)
    stress_parts = []
    for key, label in (("hy_oas", "HY OAS"), ("nfci", "NFCI"), ("move", "MOVE"), ("vix", "VIX"),
                       ("sofr_iorb", "SOFR−IORB"), ("usdjpy_rv", "엔 변동성")):
        if key not in d:
            continue
        s = d[key].dropna()
        w = s[s.index >= s.index[-1] - pd.Timedelta(days=365 * 5)]
        if len(w) < 30:
            continue
        p = float((w < s.iloc[-1]).mean() * 100)
        stress_parts.append({"id": key, "label": label, "pct": round(p)})
    if stress_parts:
        avg = float(np.mean([x["pct"] for x in stress_parts]))
        lvl = "높음" if avg >= 75 else "보통 이상" if avg >= 55 else "보통" if avg >= 35 else "낮음"
        out["stress"] = {"score": round(avg), "level": lvl, "parts": stress_parts}

    # 물가 방향
    if "core_pce" in d:
        cp = d["core_pce"].dropna()
        if len(cp) > 4:
            ch = float(cp.iloc[-1] - cp.iloc[-4])
            out["inflation"] = {"core_pce": round(float(cp.iloc[-1]), 2), "chg3m": round(ch, 2),
                                "dir": "재가속" if ch > 0.1 else "둔화" if ch < -0.1 else "정체",
                                "date": cp.index[-1].strftime("%Y-%m")}

    # 유동성 방향
    if "net_liq" in d:
        nl = d["net_liq"].dropna()
        if len(nl) > 14:
            ch = float(nl.iloc[-1] - nl.iloc[-14])
            out["liquidity"] = {"net_liq": round(float(nl.iloc[-1])), "chg13w": round(ch),
                                "dir": "확대" if ch > 50 else "축소" if ch < -50 else "횡보"}

    # 침체 경고등
    flags = []
    if "t10y3m" in d:
        c = d["t10y3m"].dropna()
        inv = c[c.index >= c.index[-1] - pd.Timedelta(days=730)]
        was_inv = bool((inv < 0).any())
        if c.iloc[-1] < 0:
            flags.append({"name": "10Y-3M 역전 중", "on": True, "note": f"현재 {c.iloc[-1]:.2f}%p"})
        elif was_inv:
            flags.append({"name": "10Y-3M 역전 해소(재정상화)", "on": True,
                          "note": "역사적으로 역전 해소 이후 침체가 시작된 경우가 많음"})
        else:
            flags.append({"name": "10Y-3M 역전", "on": False, "note": f"현재 {c.iloc[-1]:.2f}%p"})
    if "unrate" in d:
        u = d["unrate"].dropna()
        if len(u) > 15:
            u3 = u.rolling(3).mean()
            sahm = float(u3.iloc[-1] - u3.iloc[-13:-1].min())
            flags.append({"name": "삼의 법칙(실업률)", "on": sahm >= 0.5,
                          "note": f"3개월 평균 실업률이 12개월 저점 대비 {sahm:+.2f}%p (0.5 이상이면 발동)"})
    if "hy_oas" in d:
        h = d["hy_oas"].dropna()
        ch = float(h.iloc[-1] - _at(h, h.index[-1] - pd.Timedelta(days=91)))
        flags.append({"name": "HY 스프레드 급등", "on": ch >= 100,
                      "note": f"3개월 {ch:+.0f}bp (100bp 이상 확대면 경고)"})
    if "cfnai" in d:
        c = d["cfnai"].dropna()
        flags.append({"name": "CFNAI-MA3 침체 임계", "on": bool(c.iloc[-1] <= -0.7),
                      "note": f"현재 {c.iloc[-1]:.2f} (−0.7 이하면 침체 진입 신호)"})
    out["flags"] = flags
    return out


# ---------------------------------------------------------------- 규칙 기반 코멘트
def _fmt(v, dec=2):
    return "-" if v is None else f"{v:,.{dec}f}"


def commentary(rows: dict, cyc: dict) -> dict:
    """카테고리별 자동 해석 문장."""
    c = {k: [] for k in ("overview", "policy", "liquidity", "rates", "credit", "ai", "risk", "macro", "inflation", "fx")}

    def r(i):
        return rows.get(i, {})

    def chg(i, k="m1"):
        return r(i).get(k)

    # 개요
    if cyc.get("us"):
        u = cyc["us"]
        c["overview"].append(
            f"미국 경기는 '{u['phase']}' 국면으로 판단됩니다({u['desc']}). 성장 종합점수 {u['level']:+.2f}, "
            f"3개월 모멘텀 {u['mom']:+.2f}.")
    if cyc.get("kr"):
        k = cyc["kr"]
        c["overview"].append(
            f"한국 선행지수 순환변동치는 {k['level']:.1f}({k['date']}), {k['run']}개월 연속 {k['run_dir']} → '{k['phase']}' 국면.")
    if cyc.get("stress"):
        s = cyc["stress"]
        c["overview"].append(f"금융 스트레스는 '{s['level']}' 수준입니다(최근 5년 백분위 평균 {s['score']}).")
    if cyc.get("inflation"):
        i = cyc["inflation"]
        c["overview"].append(f"근원 PCE {i['core_pce']:.2f}%로 3개월 전보다 {i['chg3m']:+.2f}%p → 물가 압력 {i['dir']}.")
    if cyc.get("liquidity"):
        l = cyc["liquidity"]
        c["overview"].append(f"순유동성(연준 총자산−TGA−RRP)은 13주간 {l['chg13w']:+,}$bn → {l['dir']}.")
    on = [f["name"] for f in cyc.get("flags", []) if f["on"]]
    if on:
        c["overview"].append("켜진 경고등: " + ", ".join(on) + ".")

    # 정책
    if r("us_jp_policy"):
        c["policy"].append(f"미·일 정책금리차 {_fmt(r('us_jp_policy')['last'])}%p, 1년 변화 {_fmt(chg('us_jp_policy','y1'))}%p.")
    if r("us_kr_policy"):
        c["policy"].append(f"한·미 금리차 {_fmt(r('us_kr_policy')['last'])}%p.")

    # 유동성
    if r("reserves") and r("rrp"):
        c["liquidity"].append(
            f"지준 {_fmt(r('reserves')['last'],0)}$bn(1개월 {_fmt(chg('reserves'),1)}%), "
            f"RRP {_fmt(r('rrp')['last'],0)}$bn, TGA {_fmt(r('tga')['last'],0)}$bn.")
    if r("sofr_iorb"):
        v = r("sofr_iorb")["last"]
        msg = ("SOFR가 IORB를 웃돌아 레포시장 자금이 빠듯합니다" if v > 2 else
               "SOFR가 IORB와 거의 같은 수준(여유 완충이 얇음)입니다" if v >= -2 else
               "SOFR가 IORB 아래로 레포시장은 안정적입니다")
        c["liquidity"].append(f"SOFR−IORB {v:+.0f}bp: {msg}.")
    if r("sofr_effr"):
        c["liquidity"].append(f"SOFR−EFFR {r('sofr_effr')['last']:+.0f}bp(3년 백분위 {_fmt(r('sofr_effr')['pct3y'],0)}).")

    # 금리
    if r("t10y2y") and r("t10y3m"):
        c["rates"].append(f"10Y−2Y {r('t10y2y')['last']:+.2f}%p, 10Y−3M {r('t10y3m')['last']:+.2f}%p "
                          f"(3개월 변화 {_fmt(chg('t10y3m','m3'))}%p).")
    if r("ust10y") and r("real10") and r("bei10"):
        c["rates"].append(f"미 10년물 {r('ust10y')['last']:.2f}% = 실질 {r('real10')['last']:.2f}% + 기대인플레 {r('bei10')['last']:.2f}%. "
                          f"1개월 변화: 명목 {_fmt(chg('ust10y'))}%p, 실질 {_fmt(chg('real10'))}%p.")
    if r("fr_de"):
        c["rates"].append(f"프랑스−독일 10년 스프레드 {r('fr_de')['last']:.0f}bp(3년 백분위 {_fmt(r('fr_de')['pct3y'],0)}).")
    if r("us_jp_10y"):
        c["rates"].append(f"미·일 10년 금리차 {r('us_jp_10y')['last']:.2f}%p, 일본 10년물 {r('jgb10y').get('last', float('nan')):.3f}%.")
    if r("move"):
        c["rates"].append(f"MOVE {r('move')['last']:.0f}(3년 백분위 {_fmt(r('move')['pct3y'],0)}).")

    # 신용
    if r("hy_oas"):
        c["credit"].append(f"HY OAS {r('hy_oas')['last']:.0f}bp(1개월 {_fmt(chg('hy_oas'),0)}bp, 3년 백분위 {_fmt(r('hy_oas')['pct3y'],0)}), "
                           f"IG {r('ig_oas').get('last',0):.0f}bp, BBB {r('bbb_oas').get('last',0):.0f}bp.")
    if r("ccc_oas") and r("hy_oas"):
        c["credit"].append(f"CCC OAS 1개월 변화 {_fmt(chg('ccc_oas'),0)}bp — 취약 기업군 동향.")

    # AI
    for grp, ids in (("빅테크", ["msft", "googl", "amzn", "meta", "orcl"]),
                     ("네오클라우드", ["crwv", "nbis", "iren", "apld"])):
        dd = [(k, r(f"dd_{k}").get("last")) for k in ids if r(f"dd_{k}")]
        if dd:
            worst = min(dd, key=lambda x: x[1])
            avg = np.mean([x[1] for x in dd])
            c["ai"].append(f"{grp} 1년 고점대비 평균 낙폭 {avg:.1f}%, 가장 약한 종목 {worst[0].upper()} {worst[1]:.1f}%.")

    # 위험선호
    if r("margin_yoy"):
        c["risk"].append(f"마진부채 {_fmt(r('margin_debt').get('last'),0)}$bn, 전년비 {r('margin_yoy')['last']:+.1f}%.")
    if r("nfci"):
        v = r("nfci")["last"]
        c["risk"].append(f"NFCI {v:+.3f} → 금융여건 {'평균보다 완화적' if v < 0 else '평균보다 긴축적'}.")
    if r("usdjpy_rv"):
        c["risk"].append(f"USD/JPY 1개월 실현변동성 {r('usdjpy_rv')['last']:.1f}%(3년 백분위 {_fmt(r('usdjpy_rv')['pct3y'],0)}).")

    # 물가 세부
    def _l(i):
        return r(i).get("last") if r(i) else None
    if _l("cpi_supercore") is not None and _l("cpi_shelter") is not None:
        t = (f"CPI 슈퍼코어(주거 제외 서비스) 전년비 {_l('cpi_supercore'):.2f}%, 주거 {_l('cpi_shelter'):.2f}%, "
             f"근원 서비스 {_l('cpi_core_services'):.2f}% vs 근원 상품 {_l('cpi_core_goods'):.2f}%")
        c["inflation"].append(t + ("." if _l("cpi_core_services") is None else
                              (" → 서비스가 상품보다 끈적함(임금·주거 경로)." if _l("cpi_core_services") > (_l("cpi_core_goods") or 0) + 1 else ".")))
    if _l("cpi_energy") is not None and _l("cpi_food") is not None:
        c["inflation"].append(f"에너지 CPI {_l('cpi_energy'):+.1f}%, 식품 CPI {_l('cpi_food'):+.1f}% (전년비) — "
                              + ("에너지가 헤드라인을 근원보다 끌어올리는 중." if _l("cpi_energy") > 5 else "에너지 기여는 제한적."))
    if _l("core_cpi_3m") is not None and _l("core_pce_3m") is not None:
        t = f"3개월 연율: 근원 CPI {_l('core_cpi_3m'):.2f}%, 근원 PCE {_l('core_pce_3m'):.2f}%"
        if r("core_cpi") and r("core_cpi").get("last") is not None:
            d_ = _l("core_cpi_3m") - r("core_cpi")["last"]
            t += f" (전년비 대비 {d_:+.2f}%p → {'단기 가속' if d_ > 0.2 else '단기 둔화' if d_ < -0.2 else '전년비와 비슷'})"
        c["inflation"].append(t + ".")
    if _l("infl_br_12m") is not None:
        hs = [(l, _l(k)) for l, k in (("1개월", "infl_br_1m"), ("3개월", "infl_br_3m"), ("6개월", "infl_br_6m"), ("12개월", "infl_br_12m")) if _l(k) is not None]
        t = "Inflation Breadth(연율 3% 초과 항목 비중): " + ", ".join(f"{l} {v:.0f}%" for l, v in hs)
        md = _l("infl_median")
        if md is not None:
            t += f" · 구성항목 전년비 중앙값 {md:.2f}%"
        b12, b1 = _l("infl_br_12m"), _l("infl_br_1m")
        t += " → " + ("확산 폭이 절반 이상(광범위)" if b12 >= 50 else "일부 품목에 집중" if b12 <= 35 else "확산 정도 중간")
        if b1 is not None:
            t += f", 단기(1개월)는 12개월 대비 {'더 넓음(재가속 신호)' if b1 > b12 + 5 else '더 좁음(둔화 신호)' if b1 < b12 - 5 else '비슷함'}"
        c["inflation"].append(t + ".")
    # 원자재가 물가에 주는 압력
    def _yy(i):
        """전년비 %: 월간 PPI는 최근값 자체가 전년비, 가격 지표는 1년 변화율."""
        x = r(i)
        if not x:
            return None
        return x.get("last") if x.get("mode") != "pct" else x.get("y1")

    def _pc(i):
        return r(i).get("pct3y") if r(i) else None

    def _fm(i, name):
        v = _yy(i)
        if v is None:
            return None
        pc = _pc(i)
        return f"{name} {v:+.1f}%" + (f"(3년 백분위 {pc:.0f})" if pc is not None else "")

    def _join(items):
        return ", ".join(x for x in items if x)

    food = _join([_fm("soybean", "대두"), _fm("corn", "옥수수"), _fm("wheat", "밀"), _fm("sugar", "설탕")])
    if food:
        hot = [n for i, n in (("soybean", "대두"), ("sugar", "설탕"), ("wheat", "밀"), ("corn", "옥수수")) if (_yy(i) or 0) >= 10]
        t = f"식품 원료(전년비): {food}"
        if hot and r("cpi_food"):
            t += f" → {'·'.join(hot)} 상승이 식품 CPI(현재 {_l('cpi_food'):+.1f}%)에 시차를 두고 반영될 수 있음"
        elif r("cpi_food"):
            t += f" → 식품 CPI({_l('cpi_food'):+.1f}%)를 추가로 밀어올릴 압력은 제한적"
        c["inflation"].append(t + ".")
    metal = _join([_fm("steel_hrc", "열연코일"), _fm("iron_scrap", "철스크랩 PPI"), _fm("aluminum", "알루미늄"), _fm("silver", "은"), _fm("iron_ore", "철광석")])
    if metal:
        t = f"금속·철강(전년비): {metal}"
        st, al = _yy("steel_hrc"), _yy("aluminum")
        if st is not None and st >= 20:
            t += " → 철강 가격이 크게 올라 건설·자동차·기계 원가 압력(PPI 중간재 +14%와 같은 방향)"
        if al is not None and al < 0:
            t += "; 알루미늄은 하락해 일부 상쇄"
        c["inflation"].append(t + ".")
    fert = _join([_fm("ammonia", "암모니아(질소비료 PPI)"), _fm("phosphate", "인산비료 PPI"), _fm("natgas", "천연가스")])
    if fert:
        t = f"비료·에너지 원료: {fert}"
        ng = _yy("natgas")
        if ng is not None and ng < 0:
            t += " → 천연가스가 내려 비료 원가는 완화 방향, 농산물 가격의 추가 상승 요인은 약함"
        elif ng is not None:
            t += " → 천연가스 상승이 비료·식량 가격으로 번질 수 있음"
        c["inflation"].append(t + ".")
    if r("lithium"):
        c["inflation"].append(f"리튬·배터리 ETF(리튬 가격 대용) 전년비 {_yy('lithium'):+.1f}%, 3개월 {r('lithium').get('m3', 0):+.1f}% — 전기차·배터리 원가 방향 참고용.")
    hotc = [n for i, n in (("steel_hrc", "열연코일"), ("iron_scrap", "철스크랩"), ("soybean", "대두"), ("sugar", "설탕"), ("ammonia", "암모니아"),
                           ("phosphate", "인산비료"), ("corn", "옥수수"), ("wheat", "밀"), ("aluminum", "알루미늄"), ("silver", "은"), ("natgas", "천연가스"))
            if (_pc(i) or 0) >= 80]
    if hotc:
        c["inflation"].append(f"원자재 중 3년 백분위 80 이상(역사적 고점권): {', '.join(hotc)}.")

    if _l("cpi_pce_gap") is not None:
        c["inflation"].append(f"근원 CPI − 근원 PCE 격차 {_l('cpi_pce_gap'):+.2f}%p (CPI는 주거 비중이 큼).")

    # 실물
    if r("core_pce") and r("core_cpi"):
        c["macro"].append(f"근원 CPI {r('core_cpi')['last']:.2f}%, 근원 PCE {r('core_pce')['last']:.2f}% (전년비).")
    if r("ism"):
        c["macro"].append(f"ISM 제조업 {r('ism')['last']:.1f}({r('ism')['date'][:7]}), 지불가격 {r('ism_prices').get('last', float('nan')):.1f}.")
    sub_ = [(l, r(k)["last"]) for l, k in (("신규주문", "ism_new_orders"), ("생산", "ism_production"), ("고용", "ism_employment")) if r(k)]
    if sub_:
        c["macro"].append("ISM 제조업 세부: " + ", ".join(f"{l} {v:.1f}" for l, v in sub_) + " (50 이상 확장).")
    sv = [(l, r(k)["last"]) for l, k in (("PMI", "ism_services"), ("신규주문", "ism_services_new_orders"),
                                         ("고용", "ism_services_employment"), ("지불가격", "ism_services_prices")) if r(k)]
    if sv:
        c["macro"].append("ISM 서비스업: " + ", ".join(f"{l} {v:.1f}" for l, v in sv) + ".")
    if r("cb_confidence"):
        nt = {}
        try:
            import json as _j
            nt = _j.load(open("docs/history/cb_notes.json", encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
        fc = (nt.get(r("cb_confidence")["date"][:7]) or {}).get("confidence_forecast")
        t = f"소비자신뢰지수 {r('cb_confidence')['last']:.1f}({r('cb_confidence')['date'][:7]})" + (f", 예상 {fc:.1f}" if fc else "")
        for l, k in (("기대지수", "cb_expectations"), ("고용환경 격차", "cb_labor_diff"), ("소득 순기대치", "cb_income_net"), ("1년 기대인플레", "cb_infl_1y")):
            if r(k):
                t += f", {l} {r(k)['last']:.1f}" + (f"(직전 {r(k)['last'] - r(k)['m1']:.1f})" if r(k).get("m1") is not None else "")
        if r("cb_expectations") and r("cb_expectations")["last"] < 80:
            t += " → 기대지수가 침체 경계선 80 아래"
        c["macro"].append(t + ".")
    pp = [(l, r(k)["last"]) for l, k in (("최종수요", "ppi_fd"), ("근원", "ppi_core"), ("중간재", "ppi_int")) if r(k)]
    if pp:
        c["macro"].append("미국 PPI 전년비: " + ", ".join(f"{l} {v:+.1f}%" for l, v in pp) + ".")
    if r("real_retail") and r("retail_inv"):
        c["macro"].append(f"실질 소매판매 {r('real_retail')['last']:+.1f}% vs 소매재고 {r('retail_inv')['last']:+.1f}% (전년비).")
    if r("imp_ppi_ratio"):
        c["macro"].append(f"중국산 수입물가 ÷ 중국 PPI 전년비 {r('imp_ppi_ratio')['last']:+.1f}% "
                          f"→ {'중국 생산비보다 미국 수입가격이 더 올라 미국 측 물가 부담 확대' if r('imp_ppi_ratio')['last'] > 0 else '중국 생산비 상승이 미국 수입가격에 덜 전가됨(중국 수출업체가 일부 흡수)'}.")

    # 환율·원자재
    if r("usdkrw"):
        c["fx"].append(f"원/달러 {r('usdkrw')['last']:,.1f}원(1개월 {_fmt(chg('usdkrw'),1)}%), DXY {r('dxy').get('last',0):.1f}.")
    if r("audchf") and r("audchf").get("last") is not None:
        a = r("audchf"); p3 = a.get("pct3y")
        tone = "위험회피 쪽" if (p3 is not None and p3 <= 20) else ("위험선호 쪽" if (p3 is not None and p3 >= 80) else "중간 수준")
        c["fx"].append(f"AUD/CHF(위험선호 통화쌍) {a['last']:.4f}, 1개월 {_fmt(a.get('m1'),1)}%, 3개월 {_fmt(a.get('m3'),1)}%"
                       + (f" (3년 백분위 {p3:.0f}) → {tone}." if p3 is not None else "."))
    if r("crack321"):
        c["fx"].append(f"WTI ${r('wti').get('last',0):.1f}, 3-2-1 크랙 ${r('crack321')['last']:.1f}/bbl.")
    # 원/달러 변동 요인 분해(달러 강·약세 vs 원화 고유 강·약세): ln(원/달러) = ln(DXY) + ln(원/달러÷DXY)
    if r("usdkrw") and r("dxy") and r("dxy").get("last"):
        def _dec(k):
            p_, dd = r("usdkrw").get(k), r("dxy").get(k)
            if p_ is None or dd is None:
                return None
            base = r("dxy")["last"] - dd
            if base <= 0:
                return None
            pair = math.log(1 + p_ / 100) * 100
            usd = math.log((base + dd) / base) * 100
            return pair, usd, pair - usd

        def _lab(v, up, dn):
            return up if v >= 0.5 else dn if v <= -0.5 else "중립"
        parts = []
        for k, nm in (("m1", "1개월"), ("m3", "3개월"), ("y1", "1년")):
            x = _dec(k)
            if not x:
                continue
            pair, usd, krw = x
            lead = "달러 요인" if abs(usd) > abs(krw) else "원화 고유 요인"
            parts.append(f"{nm}: 원/달러 {pair:+.1f}% = 달러 {usd:+.1f}%({_lab(usd, '강세', '약세')}) + 원화 고유 {krw:+.1f}%({_lab(krw, '약세', '강세')}) → {lead} 주도")
        if parts:
            c["fx"].append("원/달러 변동 요인 분해 — " + " / ".join(parts) + ". (달러 = 달러인덱스 변화, 원화 고유 = 달러 전반 움직임을 뺀 원화만의 움직임)")
        if r("reer_kr") and r("reer_us"):
            c["fx"].append(f"실질실효환율 3개월 변화: 원화 {r('reer_kr')['m3']:+.1f}%, 달러 {r('reer_us')['m3']:+.1f}% "
                           f"→ 실질 기준으로 {'원화가 달러보다 더 많이 회복' if r('reer_kr')['m3'] > r('reer_us')['m3'] else '달러가 원화보다 더 강해짐'}.")
    _re = [(l, r(k)) for l, k in (("한국", "reer_kr"), ("일본", "reer_jp"), ("중국", "reer_cn"), ("미국", "reer_us"), ("유로존", "reer_eu")) if r(k)]
    if _re:
        t = "BIS 실질실효환율(2020=100, " + _re[0][1]["date"][:7] + "): " + ", ".join(f"{l} {x['last']:.1f}" for l, x in _re)
        lo = min(_re, key=lambda z: z[1]["last"])
        hi = max(_re, key=lambda z: z[1]["last"])
        t += f" → {hi[0]} 통화가 가장 고평가, {lo[0]} 통화가 가장 저평가"
        c["fx"].append(t + ".")
    return c


# ---------------------------------------------------------------- 백테스트
def backtest(fetch) -> dict:
    """미국 경기 시계 규칙을 1990년 이후 데이터에 적용해 NBER 침체와 비교한다.
    fetch(series_id) -> pd.Series (1980~ 이력). ISM은 이력이 짧아 제외(나머지 지표 평균)."""
    spec = [("CFNAIMA3", 1, None), ("GACDFSA066MSFRBPHI", 1, None), ("GACDISA066MSFRBNY", 1, None),
            ("RRSFS", 1, "yoy"), ("UNRATE", -1, "chg6"), ("IC4WSA", -1, "yoy"), ("T10Y3M", 1, None)]
    parts = {}
    for sid, sign, tf in spec:
        try:
            x = _monthly(fetch(sid))
        except Exception:  # noqa: BLE001
            continue
        if tf == "chg6": x = x - x.shift(6)
        if tf == "yoy": x = x.pct_change(12) * 100
        parts[sid] = sign * _z(x.dropna())
    rec = _monthly(fetch("USREC")).dropna()
    df = pd.concat(parts, axis=1)
    df = df[df.index >= "1990-01-01"].ffill(limit=2)
    g = df.mean(axis=1, skipna=True).dropna().rolling(2, min_periods=1).mean()
    mom = g - g.shift(3)
    ph = phase_series(g, mom)
    rec = rec.reindex(g.index).ffill().fillna(0)
    # 침체 시작월
    starts = [dt for dt, v in rec.items() if v == 1 and rec.shift(1).get(dt, 0) == 0]
    ends = [dt for dt, v in rec.items() if v == 0 and rec.shift(1).get(dt, 0) == 1]
    episodes = []
    for st in starts:
        # 침체 시작 전 12개월 안에 '수축'이 처음 켜진 시점, 없으면 '둔화' 최초 시점
        win = ph[(ph.index >= st - pd.DateOffset(months=18)) & (ph.index <= st + pd.DateOffset(months=3))]
        def first(name):
            m = win[win == name]
            return m.index[0] if len(m) else None
        f_slow, f_con = first("둔화"), first("수축")
        mo = lambda a: None if a is None else int(round((st - a).days / 30.4))
        episodes.append({"start": st.strftime("%Y-%m"), "lead_slow_m": mo(f_slow), "lead_contraction_m": mo(f_con)})
    # 오경보: 침체 아닌 시기에 '수축'이 켜진 연속 구간 수
    con = (ph == "수축")
    false_runs, prev_on, run_start = 0, False, None
    near = lambda dt: any(st - pd.DateOffset(months=12) <= dt <= en + pd.DateOffset(months=3)
                          for st, en in zip(starts, ends + [g.index[-1]] * (len(starts) - len(ends))))
    for dt, on in con.items():
        if on and not prev_on:
            run_start = dt
        if prev_on and not on and run_start is not None and not near(run_start):
            false_runs += 1
        prev_on = on
    if prev_on and run_start is not None and not near(run_start):
        false_runs += 1
    share = ph.value_counts(normalize=True).round(3).to_dict()
    rec_share = {k: round(float((rec[ph == k] == 1).mean()), 3) for k in ["확장", "둔화", "수축", "회복"] if (ph == k).any()}
    return {"period": f"{g.index[0]:%Y-%m}~{g.index[-1]:%Y-%m}", "components": list(parts.keys()),
            "episodes": episodes, "false_contraction_runs": false_runs,
            "phase_share": share, "recession_rate_by_phase": rec_share}


# ---------------------------------------------------------------- 위험 레이더
RADAR = [
    ("growth", "성장 둔화", [("philly", -1), ("empire", -1), ("cfnai", -1), ("ism", -1), ("real_retail", -1),
                          ("unrate", 1), ("claims", 1), ("t10y3m", -1), ("kr_cli", -1)]),
    ("liq_sys", "유동성: 시스템", [("net_liq", -1), ("reserves", -1), ("m2", -1), ("rrp", -1)]),
    ("liq_fund", "유동성: 단기자금시장", [("sofr_effr", 1), ("sofr_iorb", 1), ("sofr_p99", 1), ("srf", 1), ("cp_spread", 1)]),
    ("leverage", "레버리지·투자자 자금", [("margin_yoy", 1), ("margin_net", 1), ("vix", 1), ("nfci", 1)]),
    ("credit", "신용", [("hy_oas", 1), ("ig_oas", 1), ("bbb_oas", 1), ("ccc_oas", 1), ("hy_ig", 1),
                      ("euro_hy", 1), ("cdx_hy_px", -1)]),
    ("ai", "AI·네오클라우드 조달", [(f"dd_{t}", -1) for t in ("nvda", "msft", "googl", "amzn", "meta", "orcl", "crwv", "nbis", "iren", "apld")] + [("softbank_cds", 1)]
     + [(f"vol_{t}", 1) for t in ("nvda", "msft", "googl", "amzn", "meta", "orcl", "crwv", "nbis", "iren", "apld")]),
    ("kr", "한국 증시", [("kospi_dd", -1), ("vkospi", 1), ("kospi_rv", 1), ("sox_dd", -1), ("ewy_spy", -1), ("kr_foreign", -1),
                      ("kr_deposit", -1), ("kr_margin", 1)]),
    ("rates", "물가·금리 부담", [("core_pce", 1), ("pce", 1), ("cpi", 1), ("cpi_supercore", 1), ("infl_br_12m", 1), ("real10", 1), ("mort30", 1),
                             ("ust10y", 1), ("move", 1), ("ism_prices", 1), ("ppi_fd", 1), ("ppi_core", 1)]),
    ("external", "대외(달러·유럽·엔)", [("dxy", 1), ("usdkrw", 1), ("fr_de", 1), ("eu_banks_rel", -1),
                                  ("fr_bank_vol", 1), ("jgb10y", 1)]),
]


def _hot(s: pd.Series, when: pd.Timestamp, sign: int, max_gap_days: int = 120):
    x = s[s.index <= when]
    if x.empty or (when - x.index[-1]).days > max_gap_days:
        return None
    last = float(x.iloc[-1])
    w = x[x.index >= x.index[-1] - pd.Timedelta(days=365 * 3)]
    if len(w) < 12:
        return None
    p = float((w < last).mean() * 100)
    return p if sign > 0 else 100 - p


def radar(data: dict, names: dict) -> dict:
    """영역별 위험 수준(3년 백분위, 위험한 쪽이 높음)과 3개월 방향. 침체 확률이 아닌 '위험의 폭과 방향'."""
    areas = []
    for key, label, members in RADAR:
        items = []
        for sid, sign in members:
            s = data.get(sid)
            if s is None:
                continue
            s = s.dropna()
            if len(s) < 12:
                continue
            now_d = s.index[-1]
            h1 = _hot(s, now_d, sign)
            h0 = _hot(s, now_d - pd.Timedelta(days=91), sign)
            if h1 is None:
                continue
            items.append({"id": sid, "name": names.get(sid, sid), "hot": round(h1),
                          "delta": None if h0 is None else round(h1 - h0)})
        if not items:
            continue
        lvl = float(np.mean([i["hot"] for i in items]))
        ds = [i["delta"] for i in items if i["delta"] is not None]
        dl = float(np.mean(ds)) if ds else 0.0
        worse = sum(1 for d in ds if d >= 15)
        better = sum(1 for d in ds if d <= -15)
        direction = "악화" if dl >= 8 else "개선" if dl <= -8 else "횡보"
        level = "높음" if lvl >= 70 else "보통" if lvl >= 45 else "낮음"
        items.sort(key=lambda i: -(i["delta"] or 0))
        areas.append({"id": key, "label": label, "level": level, "score": round(lvl), "direction": direction,
                      "delta": round(dl), "n": len(items), "worse": worse, "better": better, "items": items})
    n_worse = sum(1 for a in areas if a["direction"] == "악화")
    n_high = sum(1 for a in areas if a["level"] == "높음")
    n = len(areas)
    if n_worse >= max(4, n // 2) or (n_worse >= 3 and n_high >= 3):
        verdict = "위험 확산"
    elif n_worse >= 2 or n_high >= 3:
        verdict = "일부 영역 악화"
    else:
        verdict = "국지적·안정"
    return {"areas": areas, "verdict": verdict, "n_worse": n_worse, "n_high": n_high, "n": n}


# ---------------------------------------------------------------- 추세(60일선)
TREND_ASSETS = [("kospi", "코스피", "px_kospi"), ("sox", "반도체(SOX)", "px_sox"), ("ewy", "한국 ETF(EWY)", "px_ewy"),
                ("spx", "미국 S&P500", "px_spx"),
                ("ixic", "나스닥 종합", "px_ixic"), ("ndx", "나스닥100(US Tech 100)", "px_ndx"), ("nvda", "엔비디아", "px_nvda")]


def trend(data: dict) -> list:
    """60일 이동평균 기준 추세 판정. 가격과 60일선의 위치 + 60일선 기울기(20일)로 4분류, 교차 후 경과일 표시."""
    out = []
    for key, label, sid in TREND_ASSETS:
        s = data.get(sid)
        if s is None:
            continue
        s = s.dropna()
        if len(s) < 220:
            continue
        m60, m200 = s.rolling(60).mean(), s.rolling(200).mean()
        px, a60, a200 = float(s.iloc[-1]), float(m60.iloc[-1]), float(m200.iloc[-1])
        slope = float(m60.iloc[-1] / m60.iloc[-21] - 1) * 100
        above = s > m60
        chg = above.astype(int).diff().fillna(0) != 0
        last_x = chg[chg].index[-1] if chg.any() else s.index[0]
        days_since = int((above.iloc[::-1] == above.iloc[-1]).cumprod().sum())
        if px >= a60 and slope >= 0:
            state, note = "상승추세", "가격이 60일선 위, 60일선 상승"
        elif px < a60 and slope < 0:
            state, note = "하락추세", "가격이 60일선 아래, 60일선 하락"
        elif px >= a60:
            state, note = "반등 시도", "가격은 60일선 위지만 60일선은 아직 하락 중(추세 전환 미확정)"
        else:
            state, note = "조정", "가격은 60일선 아래지만 60일선은 아직 상승 중"
        # 전환 확인 조건: 최근 3거래일 종가가 모두 60일선 위 + 60일선 기울기 ≥ 0
        up3 = bool(above.iloc[-3:].all())
        confirm = {"price_above_3d": up3, "slope_up": slope >= 0, "above_200": px >= a200}
        out.append({"id": key, "label": label, "price": round(px, 2), "ma60": round(a60, 2), "ma200": round(a200, 2),
                    "dist60": round((px / a60 - 1) * 100, 1), "dist200": round((px / a200 - 1) * 100, 1),
                    "slope60": round(slope, 1), "state": state, "note": note,
                    "days_in_state": days_since, "last_cross": last_x.strftime("%Y-%m-%d"),
                    "high_1y": round(float(s.iloc[-252:].max()), 2), "low_1y": round(float(s.iloc[-252:].min()), 2),
                    "dd": round((px / float(s.iloc[-252:].max()) - 1) * 100, 1), "confirm": confirm})
    return out


def curve(data: dict) -> dict:
    """미국 국채 수익률 곡선 스냅샷(만기별 금리)과 기간별 변화 유형(불/베어 플래트닝·스티프닝)."""
    mats = [("3개월", "ust3m"), ("2년", "ust2y"), ("5년", "ust5y"), ("10년", "ust10y"), ("30년", "ust30y")]
    mats = [(l, k) for l, k in mats if k in data]
    if "ust2y" not in data or "ust10y" not in data:
        return {}
    df = pd.concat([data[k] for _, k in mats], axis=1, keys=[k for _, k in mats]).ffill().dropna()
    df = df[df.index >= df.index[-1] - pd.Timedelta(days=800)]
    if len(df) < 140:
        return {}

    def regime(d2, d10):
        bear = (d2 + d10) / 2 > 0
        flat = d10 - d2 < 0
        return ("베어 " if bear else "불 ") + ("플래트닝" if flat else "스티프닝")

    out = {"asof": df.index[-1].strftime("%Y-%m-%d"), "y2": round(float(df.ust2y.iloc[-1]), 2),
           "y10": round(float(df.ust10y.iloc[-1]), 2), "mats": [l for l, _ in mats], "windows": [], "curves": []}
    for label, n in (("1주", 5), ("1개월", 21), ("3개월", 63), ("6개월", 126)):
        d2 = float(df.ust2y.iloc[-1] - df.ust2y.iloc[-1 - n]) * 100
        d10 = float(df.ust10y.iloc[-1] - df.ust10y.iloc[-1 - n]) * 100
        out["windows"].append({"label": label, "d2": round(d2), "d10": round(d10), "ds": round(d10 - d2),
                               "regime": regime(d2, d10)})
        out["curves"].append({"label": label + " 전", "date": df.index[-1 - n].strftime("%Y-%m-%d"),
                              "y": [round(float(df[k].iloc[-1 - n]), 2) for _, k in mats]})
    out["curves"].insert(0, {"label": "현재", "date": out["asof"], "y": [round(float(df[k].iloc[-1]), 2) for _, k in mats]})
    return out
