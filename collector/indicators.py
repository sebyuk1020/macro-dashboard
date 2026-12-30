"""지표 목록. 여기에 한 줄 추가하면 대시보드에 자동으로 나타난다.

필드
- id: 고유 키
- name: 표시 이름
- cat / sub: 탭 / 탭 안의 묶음
- unit: 단위 표기
- freq: D(일) W(주) M(월) Q(분기)
- src: 출처 표기
- fetch: 데이터를 가져오는 함수 (pandas.Series 반환)
- deps + calc: 다른 지표로 계산하는 경우
- tf: 'yoy'면 전년동기비(%)로 변환, 'bp'면 x100
- risk: +1 = 오르면 위험·긴축 신호, -1 = 내리면 위험 신호, 0 = 중립
- desc: 지표 설명 (대시보드 툴팁)
- proxy: 유료 지표 대신 쓰는 대용 지표면 원래 지표 이름
"""
from __future__ import annotations

import pandas as pd

import sources as S

CATEGORIES = [
    ("policy", "중앙은행·정책금리"),
    ("liquidity", "유동성·단기자금"),
    ("rates", "금리·수익률곡선"),
    ("credit", "신용시장"),
    ("ai", "AI 신용리스크"),
    ("risk", "레버리지·위험선호"),
    ("macro", "실물·물가"),
    ("inflation", "물가 세부(CPI·PCE)"),
    ("fx", "환율·원자재"),
    ("kr", "한국 증시"),
]


def I(id, name, cat, sub, unit, freq, src, fetch=None, deps=None, calc=None, tf=None,
      risk=0, desc="", proxy=None, dec=2, chg=None):
    return dict(id=id, name=name, cat=cat, sub=sub, unit=unit, freq=freq, src=src,
                fetch=fetch, deps=deps or [], calc=calc, tf=tf, risk=risk, desc=desc,
                proxy=proxy, dec=dec, chg=chg)


def fresh_fred(sid, col, kind="nominal", minus=None):
    """FRED 값 뒤에, 재무부 공식 일별 곡선에만 있는 더 최근 날짜를 이어 붙인다(FRED는 하루쯤 늦다). 재무부 접속 실패 시 FRED만 사용."""
    def run():
        base = S.fred(sid)
        try:
            t = S.treasury_col(col, kind, minus)
            t = t[t.index > base.index[-1]]
        except Exception as e:  # noqa: BLE001
            print(f"    (재무부 곡선 사용 못함 → FRED만) {str(e)[:150]}", flush=True)
            return base
        return pd.concat([base, t]) if len(t) else base
    return run


def _comp_frame(d, ids):
    x = pd.concat([d[i].dropna().rename(i) for i in ids], axis=1)
    x.index = x.index.to_period("M").to_timestamp()
    x = x.groupby(level=0).last()
    return x.dropna(thresh=len(ids) - 1)


def _breadth(ids, th):
    def f(d):
        x = _comp_frame(d, ids)
        return ((x > th).sum(axis=1) / x.notna().sum(axis=1) * 100).dropna()
    return f


def _median_yoy(ids):
    return lambda d: _comp_frame(d, ids).median(axis=1).dropna()


LEAF = ['cpi_core_goods', 'cpi_rent', 'cpi_oer', 'cpi_food', 'cpi_energy', 'cpi_medical', 'cpi_transp_svc', 'pce_goods', 'pce_services', 'pce_food', 'pce_energy']


def fred(sid, **kw):
    return lambda: S.fred(sid, **kw)


def yh(t):
    return lambda: S.yahoo(t)


def first_ok(*fns):
    def run():
        errs = []
        for f in fns:
            try:
                s = f()
                if s is not None and len(s):
                    return s
            except Exception as e:  # noqa: BLE001
                errs.append(str(e)[:80])
                print(f"    (대체 경로로 넘어감) {str(e)[:400]}", flush=True)
        raise RuntimeError(" / ".join(errs))
    return run


def boj_call_actual():
    """일본은행 무담보콜 익일물 실제 시장 평균금리(일본은행 통계) → 실패 시 수동 파일."""
    try:
        return S.boj("FM01", "STRDCLUCON")
    except Exception:  # noqa: BLE001
        df = pd.read_csv("manual/boj_policy_rate.csv", parse_dates=["date"])
        s = df.set_index("date")["rate"]
        idx = pd.date_range(s.index.min(), pd.Timestamp.today(), freq="D")
        return s.reindex(idx).ffill()


def boj_rate():
    """일본은행 정책금리(목표). 실제 콜금리는 목표보다 0.0x%p 낮게 형성되므로 가장 가까운 0.25%p 단계로 맞춘다.
    2024-03-19 이전은 마이너스금리(-0.1%), 이후 7월 말까지는 '0~0.1%'(중간값 0.05%)."""
    a = boj_call_actual()
    t = (a / 0.25).round() * 0.25
    t[a.index < pd.Timestamp("2024-03-19")] = -0.1
    t[(a.index >= pd.Timestamp("2024-03-19")) & (a.index < pd.Timestamp("2024-07-31"))] = 0.05
    return t


def realized_vol(s: pd.Series, win=21) -> pd.Series:
    import numpy as np
    r = np.log(s).diff()
    return (r.rolling(win).std() * (252 ** 0.5) * 100).dropna()


def drawdown(s: pd.Series, win=252) -> pd.Series:
    return (s / s.rolling(win, min_periods=20).max() - 1) * 100


def spread(a, b, mult=1.0):
    return lambda d: (d[a] - d[b]) * mult


def align_diff(a, b, mult=1.0):
    def f(d):
        x = pd.concat([d[a], d[b]], axis=1).ffill().dropna()
        # 한쪽만 먼저 갱신된 날(예: 금리 인상 직후 IORB만 새 값)을 계산하면 가짜 급변이 생기므로
        # 두 시리즈가 모두 존재하는 마지막 날짜까지만 쓴다
        end = min(d[a].dropna().index.max(), d[b].dropna().index.max())
        x = x[x.index <= end]
        return (x.iloc[:, 0] - x.iloc[:, 1]) * mult
    return f


def monthly_gap(cp, tb, mult=1.0):
    """월평균 CP(매월 1일자) − 같은 달 T-Bill 일간값의 평균. 월평균과 하루치 값을 섞으면 가짜 급등이 생겨 같은 기준으로 맞춘다."""
    cp = cp.dropna()
    m = tb.dropna().resample("MS").mean()
    return ((cp - m.reindex(cp.index)).dropna()) * mult


def weekly_net_liq(d):
    x = pd.concat([d["walcl"], d["tga"], d["rrp"]], axis=1).ffill().dropna()
    x = x[x.index.dayofweek == 2]  # 수요일 기준
    return x.iloc[:, 0] - x.iloc[:, 1] - x.iloc[:, 2]


def yoy_ratio(a, b):
    """(1+a)/(1+b)-1 : 두 지수 비율의 전년비"""
    def f(d):
        def mon(s):  # 월초/월말 표기 차이를 없애기 위해 월말로 통일
            s = s.copy()
            s.index = s.index + pd.offsets.MonthEnd(0)
            return s[~s.index.duplicated(keep="last")]
        x = pd.concat([mon(d[a]), mon(d[b])], axis=1).dropna()
        return ((1 + x.iloc[:, 0] / 100) / (1 + x.iloc[:, 1] / 100) - 1) * 100
    return f


def crack_321(d):
    x = pd.concat([d["rbob"], d["ho"], d["wti"]], axis=1).dropna()
    return (2 * x.iloc[:, 0] * 42 + x.iloc[:, 1] * 42 - 3 * x.iloc[:, 2]) / 3


def diesel_crack(d):
    x = pd.concat([d["ho"], d["brent"]], axis=1).dropna()
    return x.iloc[:, 0] * 42 - x.iloc[:, 1]


def ratio(a, b, base=100):
    def f(d):
        x = pd.concat([d[a], d[b]], axis=1).dropna()
        r = x.iloc[:, 0] / x.iloc[:, 1]
        return r / r.iloc[0] * base
    return f


def avg_of(*ids):
    def f(d):
        return pd.concat([d[i] for i in ids if i in d], axis=1).mean(axis=1, skipna=True).dropna()
    return f


INDICATORS = [
    # ================================================================ 중앙은행·정책금리
    I("fed_rate", "미국 기준금리(상단)", "policy", "정책금리", "%", "D", "FRED", fred("DFEDTARU"),
      desc="FOMC 연방기금금리 목표 범위 상단"),
    I("ecb_rate", "ECB 예금금리", "policy", "정책금리", "%", "D", "FRED", fred("ECBDFR"),
      desc="ECB의 실질적 정책금리(예금 퍼실리티 금리)"),
    I("boj_rate", "일본 정책금리(목표)", "policy", "정책금리", "%", "D", "일본은행(콜금리를 목표 단계로 환산)", boj_rate,
      desc="일본은행이 무담보콜 익일물 금리를 유도하는 목표 수준. 일본은행은 별도 기준금리를 공시하지 않고 이 목표를 정책금리로 삼음. 실제 시장금리는 아래 별도 지표"),
    I("boj_call", "일본 무담보콜 O/N 실제금리", "policy", "정책금리", "%", "D", "일본은행", boj_call_actual, dec=3,
      desc="은행끼리 담보 없이 하룻밤 빌려주는 시장의 실제 평균금리. 목표(정책금리)보다 보통 0.0x%p 낮게 형성"),
    I("bok_rate", "한국 기준금리", "policy", "정책금리", "%", "D", "한국은행 ECOS",
      first_ok(lambda: S.ecos("722Y001", "D", "0101000"), lambda: S.ecos("722Y001", "M", "0101000")),
      desc="한국은행 기준금리"),
    I("us_jp_policy", "미·일 정책금리차", "policy", "금리차", "%p", "D", "계산",
      deps=["fed_rate", "boj_rate"], calc=align_diff("fed_rate", "boj_rate"),
      desc="미국 기준금리 − 일본 정책금리. 좁혀지면 엔캐리 청산 압력"),
    I("us_kr_policy", "한·미 기준금리차", "policy", "금리차", "%p", "D", "계산",
      deps=["bok_rate", "fed_rate"], calc=align_diff("bok_rate", "fed_rate"),
      desc="한국 − 미국. 마이너스가 클수록 원화 약세·자본유출 압력"),

    # ================================================================ 유동성·단기자금
    I("reserves", "은행 지급준비금", "liquidity", "연준 유동성", "$bn", "W", "FRED",
      lambda: S.fred("WRESBAL") / 1000,
      risk=-1, desc="은행이 연준에 예치한 지준. 줄면 단기자금시장 긴장"),
    I("tga", "TGA(재무부 일반계정)", "liquidity", "연준 유동성", "$bn", "W", "FRED",
      lambda: S.fred("WTREGEN") / 1000, risk=+1,
      desc="재무부 현금. 늘면 시중 유동성을 흡수"),
    I("tga_daily", "TGA 일간", "liquidity", "연준 유동성", "$bn", "D", "미 재무부", S.treasury_tga_daily,
      risk=+1, desc="재무부 일일 현금잔고(DTS)"),
    I("rrp", "역레포(ON RRP) 잔고", "liquidity", "연준 유동성", "$bn", "D", "FRED", fred("RRPONTSYD"), chg="diff",
      desc="MMF 등이 연준에 맡긴 초과 현금. 바닥이면 완충재 소진"),
    I("walcl", "연준 총자산", "liquidity", "연준 유동성", "$bn", "W", "FRED",
      lambda: S.fred("WALCL") / 1000, desc="연준 대차대조표 규모(QT 진행 상황)"),
    I("net_liq", "순유동성(총자산−TGA−RRP)", "liquidity", "연준 유동성", "$bn", "W", "계산",
      deps=["walcl", "tga", "rrp"], calc=weekly_net_liq, risk=-1,
      desc="시장에 실제로 풀린 달러 유동성 추정치. 위험자산과 동행"),
    I("sofr", "SOFR", "liquidity", "단기자금 금리", "%", "D", "FRED", fred("SOFR"),
      desc="미 국채 담보 익일물 레포 금리"),
    I("effr", "EFFR(실효연방기금금리)", "liquidity", "단기자금 금리", "%", "D", "FRED", fred("EFFR"),
      desc="무담보 은행간 익일물 금리"),
    I("iorb", "IORB(지준부리)", "liquidity", "단기자금 금리", "%", "D", "FRED", fred("IORB"),
      desc="연준이 지준에 주는 이자. 단기금리의 기준선"),
    I("sofr_effr", "SOFR − EFFR", "liquidity", "단기자금 스프레드", "bp", "D", "계산",
      deps=["sofr", "effr"], calc=align_diff("sofr", "effr", 100), risk=+1, dec=0,
      desc="플러스로 커지면 담보자금(레포) 수요 과열 = 유동성 부족 신호"),
    I("sofr_iorb", "SOFR − IORB", "liquidity", "단기자금 스프레드", "bp", "D", "계산",
      deps=["sofr", "iorb"], calc=align_diff("sofr", "iorb", 100), risk=+1, dec=0,
      desc="SOFR가 IORB를 넘으면 지준이 '충분' 수준 아래로 내려왔다는 신호"),
    I("sofr_p99", "SOFR 99퍼센타일 − SOFR", "liquidity", "단기자금 스프레드", "bp", "D", "뉴욕연은",
      lambda: (S.nyfed_rate("secured/sofr", "percentPercentile99")
               - S.nyfed_rate("secured/sofr", "percentRate")) * 100, risk=+1, dec=0,
      desc="레포 금리 분포 꼬리. 튀면 일부 참가자 자금조달 압박"),
    I("m2", "M2 통화량 증가율", "liquidity", "시스템 유동성", "% YoY", "M", "FRED", fred("M2SL"), tf="yoy",
      risk=-1, dec=1, desc="광의통화 전년비. 느리게 움직이는 장기 유동성 방향(단기 시장과는 연결 약함)"),
    I("mmf", "MMF 총자산(분기)", "liquidity", "투자자 자금", "$bn", "Q", "FRED(Z.1)",
      lambda: S.fred("MMMFFAQ027S") / 1000, dec=0,
      desc="머니마켓펀드 잔고. 위험자산으로 이동할 수 있는 대기 자금(분기 자료라 늦음)"),
    I("srf", "연준 상설레포(SRF) 이용액", "liquidity", "단기자금 스트레스", "$bn", "D", "FRED",
      fred("RPONTSYD"), risk=+1, dec=1, chg="diff",
      desc="은행·딜러가 연준에서 급전을 빌린 규모. 0이 정상이고 커지면 자금시장 경색 신호"),
    I("cp_spread", "CP − T-Bill 스프레드(3M)", "liquidity", "단기자금 스트레스", "bp", "M", "FRED 계산",
      deps=["cp3m", "tb3m"], calc=lambda d: monthly_gap(d["cp3m"], d["tb3m"], 100), risk=+1, dec=0,
      desc="우량 기업어음 금리(월평균) − 같은 달 3개월 국채금리 평균. 기업의 단기 조달 압력(벌어지면 경색). 월 자료라 최신 달은 다음 달 중순에 나옴"),
    I("kr_deposit", "한국 투자자예탁금", "liquidity", "한국 투자자 자금", "조원", "D", "한국은행 ECOS",
      first_ok(lambda: S.ecos_find(["증시"], "예탁금", "D") / 1e12, lambda: S.ecos_find(["증시"], "예탁금", "M") / 1e12),
      dec=1, desc="증권사 계좌에 맡긴 투자 대기 자금"),
    I("kr_margin", "한국 신용융자잔고", "liquidity", "한국 투자자 자금", "조원", "D", "한국은행 ECOS",
      first_ok(lambda: S.ecos_find(["증시"], "신용", "D") / 1e12, lambda: S.ecos_find(["증시"], "신용", "M") / 1e12),
      risk=+1, dec=1, desc="빚내서 투자한 규모. 급증은 과열, 급감은 강제청산 신호"),
    I("sofr_vol", "SOFR 거래량", "liquidity", "단기자금 거래량", "$bn", "D", "뉴욕연은",
      lambda: S.nyfed_rate("secured/sofr", "volumeInBillions"), dec=0,
      desc="SOFR 기준 레포 거래 규모"),
    I("effr_vol", "EFFR 거래량", "liquidity", "단기자금 거래량", "$bn", "D", "뉴욕연은",
      lambda: S.nyfed_rate("unsecured/effr", "volumeInBillions"), dec=0,
      desc="연방기금시장 거래 규모"),

    # ================================================================ 금리·수익률곡선
    I("ust3m", "미국 3개월물", "rates", "미국 국채", "%", "D", "FRED", fresh_fred("DGS3MO","3 Mo")),
    I("ust2y", "미국 2년물", "rates", "미국 국채", "%", "D", "FRED", fresh_fred("DGS2","2 Yr"),
      desc="향후 2년 정책금리 기대를 반영"),
    I("ust10y", "미국 10년물", "rates", "미국 국채", "%", "D", "FRED", fresh_fred("DGS10","10 Yr"), risk=+1),
    I("ust30y", "미국 30년물", "rates", "미국 국채", "%", "D", "FRED", fresh_fred("DGS30","30 Yr"), risk=+1,
      desc="재정·기간 프리미엄에 민감"),
    I("ust5y", "미국 5년물", "rates", "미국 국채", "%", "D", "FRED", fresh_fred("DGS5","5 Yr"), risk=+1),
    I("t5y2y", "미국 5Y − 2Y", "rates", "미국 국채", "%p", "D", "FRED 계산", deps=["ust5y", "ust2y"],
      calc=align_diff("ust5y", "ust2y"),
      desc="중기 구간의 기울기. 연준 금리 경로(인하·인상 기대)를 가장 민감하게 반영"),
    I("t10y2y", "미국 10Y − 2Y", "rates", "미국 국채", "%p", "D", "FRED", fresh_fred("T10Y2Y","10 Yr",minus="2 Yr"),
      desc="역전(−) 후 재정상화(+)될 때 경기침체가 뒤따른 경우가 많음"),
    I("t10y3m", "미국 10Y − 3M", "rates", "미국 국채", "%p", "D", "FRED", fresh_fred("T10Y3M","10 Yr",minus="3 Mo"),
      desc="뉴욕연은 침체확률 모형의 기반 지표"),
    I("real10", "미국 10년 실질금리(TIPS)", "rates", "미국 국채", "%", "D", "FRED", fresh_fred("DFII10","10 YR","real"), risk=+1,
      desc="높을수록 성장주·금에 부담"),
    I("bei10", "10년 기대인플레이션(BEI)", "rates", "미국 국채", "%", "D", "FRED", fred("T10YIE"),
      desc="명목 10년 − TIPS 10년"),
    I("move", "MOVE 지수", "rates", "미국 국채", "pt", "D", "Yahoo", yh("^MOVE"), risk=+1, dec=1,
      desc="미 국채 옵션 내재변동성(채권판 VIX)"),
    I("mort30", "30년 모기지 금리", "rates", "미국 국채", "%", "W", "FRED", fred("MORTGAGE30US"), risk=+1),
    I("jgb2y", "일본 2년물", "rates", "일본", "%", "D", "일본 재무성", lambda: S.jgb("2Y"), dec=3),
    I("jgb10y", "일본 10년물", "rates", "일본", "%", "D", "일본 재무성", lambda: S.jgb("10Y"), dec=3,
      risk=+1),
    I("us_jp_2y", "미·일 2년물 금리차", "rates", "일본", "%p", "D", "계산",
      deps=["ust2y", "jgb2y"], calc=align_diff("ust2y", "jgb2y"), desc="USD/JPY와 동행하는 경향"),
    I("us_jp_10y", "미·일 10년물 금리차", "rates", "일본", "%p", "D", "계산",
      deps=["ust10y", "jgb10y"], calc=align_diff("ust10y", "jgb10y")),
    I("de10y", "독일 10년물", "rates", "유럽", "%", "D", "Stooq/FRED",
      first_ok(lambda: S.bundesbank("BBSIS", "D.I.ZAR.ZI.EUR.S1311.B.A604.R10XX.R.A.A._Z._Z.A"),
               lambda: S.stooq("10dey.b"), fred("IRLTLT01DEM156N"))),
    I("fr10y", "프랑스 10년물(월평균)", "rates", "유럽", "%", "M", "Stooq/FRED",
      first_ok(lambda: S.stooq("10fry.b"), fred("IRLTLT01FRM156N")), risk=+1,
      desc="일간 무료 출처가 막혀 OECD 월평균 사용(1~2개월 지연)"),
    I("it10y", "이탈리아 10년물(월평균)", "rates", "유럽", "%", "M", "Stooq/FRED",
      first_ok(lambda: S.stooq("10ity.b"), fred("IRLTLT01ITM156N"))),
    I("fr_de", "프랑스 − 독일 10년물 스프레드", "rates", "유럽", "bp", "M", "계산",
      deps=["fr10y", "de10y_m"], calc=align_diff("fr10y", "de10y_m", 100), risk=+1, dec=0,
      desc="프랑스 재정위험 프리미엄(월평균 기준, OECD 자료라 1~2개월 늦음). 국가 CDS의 무료 대용 지표",
      proxy="프랑스 국가 5Y CDS"),
    I("kr3y", "한국 국고채 3년", "rates", "한국", "%", "D", "한국은행 ECOS",
      lambda: S.ecos("817Y002", "D", "010200000"), dec=3),
    I("kr10y", "한국 국고채 10년", "rates", "한국", "%", "D", "한국은행 ECOS",
      lambda: S.ecos("817Y002", "D", "010210000"), dec=3),

    # ================================================================ 신용시장
    I("hy_oas", "HY OAS", "credit", "미국 회사채 스프레드", "bp", "D", "FRED(ICE BofA)",
      lambda: S.fred("BAMLH0A0HYM2") * 100, risk=+1, dec=0, desc="하이일드 회사채 가산금리"),
    I("ig_oas", "IG OAS", "credit", "미국 회사채 스프레드", "bp", "D", "FRED(ICE BofA)",
      lambda: S.fred("BAMLC0A0CM") * 100, risk=+1, dec=0, desc="투자등급 회사채 가산금리"),
    I("bbb_oas", "BBB OAS", "credit", "미국 회사채 스프레드", "bp", "D", "FRED(ICE BofA)",
      lambda: S.fred("BAMLC0A4CBBB") * 100, risk=+1, dec=0, desc="투자등급 최하단. 강등 위험의 바로미터"),
    I("ccc_oas", "CCC OAS", "credit", "미국 회사채 스프레드", "bp", "D", "FRED(ICE BofA)",
      lambda: S.fred("BAMLH0A3HYC") * 100, risk=+1, dec=0, desc="가장 취약한 기업군. 가장 먼저 움직임"),
    I("hy_ig", "HY − IG 스프레드", "credit", "미국 회사채 스프레드", "bp", "D", "계산",
      deps=["hy_oas", "ig_oas"], calc=align_diff("hy_oas", "ig_oas"), risk=+1, dec=0,
      desc="신용 차별화 정도. 확대되면 위험회피"),
    I("cdx_hy_px", "HYG/IEF 비율 (CDX HY 대용)", "credit", "CDS 지수 대용", "지수", "D", "Yahoo 계산",
      deps=["hyg", "ief"], calc=ratio("hyg", "ief"), risk=-1, proxy="CDX HY 5Y",
      desc="하이일드 ETF ÷ 국채 ETF. 하락 = 신용위험 확대"),
    I("cdx_ig_px", "LQD/IEF 비율 (CDX IG 대용)", "credit", "CDS 지수 대용", "지수", "D", "Yahoo 계산",
      deps=["lqd", "ief"], calc=ratio("lqd", "ief"), risk=-1, proxy="CDX IG 5Y",
      desc="투자등급 ETF ÷ 국채 ETF. 하락 = 신용위험 확대"),
    I("euro_hy", "유로 HY OAS", "credit", "유럽 재정·은행", "bp", "D", "FRED(ICE BofA)",
      lambda: S.fred("BAMLHE00EHYIOAS") * 100, risk=+1, dec=0, proxy="iTraxx Crossover"),
    I("eu_banks_rel", "유럽 은행주 / 유럽 증시", "credit", "유럽 재정·은행", "지수", "D", "Yahoo 계산",
      deps=["eufn", "vgk"], calc=ratio("eufn", "vgk"), risk=-1, proxy="iTraxx Senior Financials 5Y",
      desc="유럽 금융주 상대강도. 하락 = 은행 신용 우려"),
    I("bnp", "BNP Paribas 주가", "credit", "유럽 재정·은행", "€", "D", "Yahoo", yh("BNP.PA"), risk=-1,
      proxy="BNP 선순위 5Y CDS"),
    I("socgen", "Société Générale 주가", "credit", "유럽 재정·은행", "€", "D", "Yahoo", yh("GLE.PA"), risk=-1,
      proxy="SocGen 선순위 5Y CDS"),
    I("cagri", "Crédit Agricole 주가", "credit", "유럽 재정·은행", "€", "D", "Yahoo", yh("ACA.PA"), risk=-1,
      proxy="Crédit Agricole 선순위 5Y CDS"),
    I("fr_bank_vol", "프랑스 3대 은행 평균 변동성(21일)", "credit", "유럽 재정·은행", "%", "D", "계산",
      deps=["bnp", "socgen", "cagri"],
      calc=lambda d: pd.concat([realized_vol(d[k]) for k in ("bnp", "socgen", "cagri")], axis=1).mean(axis=1),
      risk=+1, dec=1, proxy="프랑스 은행채 스프레드",
      desc="주가 변동성은 CDS와 강하게 동행(머튼 모형)"),

    # ================================================================ 레버리지·위험선호
    I("margin_debt", "FINRA 마진부채", "risk", "FINRA 레버리지", "$bn", "M", "FINRA(월 1회 수동 갱신)",
      first_ok(lambda: S.finra_margin()["debit"]), risk=+1, dec=0, desc="신용거래 잔고(증권 담보 대출)"),
    I("z1_margin", "증권사 고객 마진대출(연준 Z.1)", "risk", "FINRA 레버리지", "$bn", "Q", "FRED(연준 Z.1)",
      lambda: S.fred("BOGZ1FL663067003Q") / 1000, risk=+1, dec=0, proxy="FINRA 마진부채 보조",
      desc="FINRA 자료가 막힐 때를 대비한 분기 자료(증권사의 고객 신용대출)"),
    I("finra_cash", "FINRA 현금계좌 대기자금", "risk", "FINRA 레버리지", "$bn", "M", "FINRA",
      lambda: S.finra_margin()["cash"], dec=0, desc="현금계좌의 여유 현금(Free credit, cash)"),
    I("finra_margin_cr", "FINRA 마진계좌 대기자금", "risk", "FINRA 레버리지", "$bn", "M", "FINRA",
      lambda: S.finra_margin()["margin_credit"], dec=0, desc="마진계좌의 여유 현금(Free credit, margin)"),
    I("margin_net", "순마진부채(부채 − 대기자금)", "risk", "FINRA 레버리지", "$bn", "M", "계산",
      deps=["margin_debt", "finra_cash", "finra_margin_cr"],
      calc=lambda d: d["margin_debt"] - d["finra_cash"] - d["finra_margin_cr"], risk=+1, dec=0,
      desc="마이너스 → 플러스 전환 등 극단값은 과열 신호"),
    I("margin_yoy", "마진부채 전년비", "risk", "FINRA 레버리지", "%", "M", "계산",
      deps=["margin_debt"], calc=lambda d: d["margin_debt"].pct_change(12) * 100, risk=+1, dec=1,
      desc="+50% 이상은 과거 고점 부근에서 자주 나타남"),
    I("nfci", "시카고 연은 금융환경지수(NFCI)", "risk", "금융환경", "pt", "W", "FRED", fred("NFCI"),
      risk=+1, dec=3, desc="0보다 크면 평균보다 긴축적"),
    I("anfci", "조정 NFCI", "risk", "금융환경", "pt", "W", "FRED", fred("ANFCI"), risk=+1, dec=3,
      desc="경기 상황을 제거한 순수 금융여건"),
    I("vix", "VIX", "risk", "변동성", "pt", "D", "Yahoo", yh("^VIX"), risk=+1, dec=1),
    I("usdjpy_rv", "USD/JPY 1개월 실현변동성", "risk", "엔캐리", "%", "D", "계산",
      deps=["usdjpy"], calc=lambda d: realized_vol(d["usdjpy"]), risk=+1, dec=1,
      proxy="USD/JPY 1M 내재변동성", desc="엔 변동성이 급등하면 캐리트레이드 청산 위험"),
    I("jpy_cot", "엔 선물 투기적 순포지션", "risk", "엔캐리", "천계약", "W", "CFTC", S.cftc_net,
      dec=1, chg="diff", proxy="USD/JPY 위험반전(RR)",
      desc="+면 엔 매수(롱) 우위. 쏠림이 클수록 되돌림 위험"),

    # ================================================================ 실물·물가
    I("cpi", "미국 CPI", "macro", "미국 물가", "% YoY", "M", "FRED", fred("CPIAUCSL"), tf="yoy", risk=+1),
    I("core_cpi", "미국 근원 CPI", "macro", "미국 물가", "% YoY", "M", "FRED", fred("CPILFESL"), tf="yoy", risk=+1),
    I("pce", "미국 PCE", "macro", "미국 물가", "% YoY", "M", "FRED", fred("PCEPI"), tf="yoy", risk=+1),
    I("core_pce", "미국 근원 PCE", "macro", "미국 물가", "% YoY", "M", "FRED", fred("PCEPILFE"), tf="yoy",
      risk=+1, desc="연준이 목표(2%)로 삼는 물가"),
    # ================================================================ 물가 세부(CPI·PCE 구성항목)
    I("cpi_core_goods", "CPI 근원 상품", "inflation", "CPI 세부", "% YoY", "M", "FRED", fred("CUSR0000SACL1E"), tf="yoy", risk=+1,
      desc="식품·에너지 제외 상품. 관세·공급망 영향이 큰 항목"),
    I("cpi_core_services", "CPI 근원 서비스(에너지 제외 서비스)", "inflation", "CPI 세부", "% YoY", "M", "FRED", fred("CUSR0000SASLE"), tf="yoy", risk=+1,
      desc="임금·주거 영향이 큰 끈적한 물가"),
    I("cpi_supercore", "CPI 슈퍼코어(주거 제외 서비스)", "inflation", "CPI 세부", "% YoY", "M", "FRED", fred("CUSR0000SASL2RS"), tf="yoy", risk=+1,
      desc="임대료를 뺀 서비스 물가. 연준이 임금·수요 압력을 볼 때 주목"),
    I("cpi_shelter", "CPI 주거", "inflation", "CPI 세부", "% YoY", "M", "FRED", fred("CUSR0000SAH1"), tf="yoy", risk=+1,
      desc="CPI에서 비중이 가장 큰 항목. 시차를 두고 움직임"),
    I("cpi_rent", "CPI 임대료(주거용)", "inflation", "CPI 세부", "% YoY", "M", "FRED", fred("CUSR0000SEHA"), tf="yoy", risk=+1),
    I("cpi_oer", "CPI 주거비 환산(자가 귀속 임대료)", "inflation", "CPI 세부", "% YoY", "M", "FRED", fred("CUSR0000SEHC"), tf="yoy", risk=+1),
    I("cpi_food", "CPI 식품", "inflation", "CPI 세부", "% YoY", "M", "FRED", fred("CPIUFDSL"), tf="yoy", risk=+1),
    I("cpi_energy", "CPI 에너지", "inflation", "CPI 세부", "% YoY", "M", "FRED", fred("CPIENGSL"), tf="yoy", risk=+1,
      desc="유가·가스·전기요금. 변동이 커서 근원에서 제외"),
    I("cpi_medical", "CPI 의료서비스·의료품", "inflation", "CPI 세부", "% YoY", "M", "FRED", fred("CPIMEDSL"), tf="yoy", risk=+1),
    I("cpi_transp_svc", "CPI 교통서비스", "inflation", "CPI 세부", "% YoY", "M", "FRED", fred("CUSR0000SAS4"), tf="yoy", risk=+1,
      desc="자동차 보험·수리·항공료 등"),
    I("core_cpi_3m", "근원 CPI 3개월 연율", "inflation", "물가 모멘텀(3개월 연율)", "%", "M", "FRED 계산",
      lambda: _ann3("CPILFESL"), risk=+1, desc="최근 3개월 상승률을 1년으로 환산. 전년비보다 방향 전환을 빨리 보여줌"),
    I("cpi_supercore_3m", "CPI 슈퍼코어 3개월 연율", "inflation", "물가 모멘텀(3개월 연율)", "%", "M", "FRED 계산",
      lambda: _ann3("CUSR0000SASL2RS"), risk=+1),
    I("core_pce_3m", "근원 PCE 3개월 연율", "inflation", "물가 모멘텀(3개월 연율)", "%", "M", "FRED 계산",
      lambda: _ann3("PCEPILFE"), risk=+1),
    I("cpi_pce_gap", "근원 CPI − 근원 PCE 격차", "inflation", "물가 모멘텀(3개월 연율)", "%p", "M", "FRED 계산",
      deps=["core_cpi", "core_pce"], calc=align_diff("core_cpi", "core_pce"),
      desc="CPI는 주거 비중이 크고 PCE는 의료·금융서비스 비중이 큼. 격차가 커지면 주거 쪽 영향"),
    I("infl_br_1m", "Inflation Breadth 1개월(연율 3% 초과 비중)", "inflation", "Inflation Breadth", "%", "M", "FRED 계산",
      lambda: _breadth_h(1), risk=+1,
      desc="CPI·PCE 구성항목 중 1개월 상승률을 연율로 환산해 3%를 넘는 항목의 비율(동일가중). 변동이 큰 단기 신호"),
    I("infl_br_3m", "Inflation Breadth 3개월(연율 3% 초과 비중)", "inflation", "Inflation Breadth", "%", "M", "FRED 계산",
      lambda: _breadth_h(3), risk=+1, desc="3개월 상승률 연율 기준"),
    I("infl_br_6m", "Inflation Breadth 6개월(연율 3% 초과 비중)", "inflation", "Inflation Breadth", "%", "M", "FRED 계산",
      lambda: _breadth_h(6), risk=+1, desc="6개월 상승률 연율 기준"),
    I("infl_br_12m", "Inflation Breadth 12개월(3% 초과 비중)", "inflation", "Inflation Breadth", "%", "M", "FRED 계산",
      lambda: _breadth_h(12), risk=+1,
      desc="12개월(전년비) 상승률이 3%를 넘는 항목의 비율. 50% 이상이면 물가 압력이 절반 넘는 품목으로 확산"),
    I("infl_median", "구성항목 전년비 중앙값", "inflation", "Inflation Breadth", "%", "M", "계산",
      deps=LEAF, calc=_median_yoy(LEAF), risk=+1,
      desc="11개 구성항목 전년비의 중앙값. 에너지 같은 극단값 영향을 덜 받는 전반적 물가 수준"),
    I("pce_goods", "PCE 상품", "inflation", "PCE 세부", "% YoY", "M", "FRED", fred("DGDSRG3M086SBEA"), tf="yoy", risk=+1),
    I("pce_services", "PCE 서비스", "inflation", "PCE 세부", "% YoY", "M", "FRED", fred("DSERRG3M086SBEA"), tf="yoy", risk=+1),
    I("pce_food", "PCE 식품(가정용)", "inflation", "PCE 세부", "% YoY", "M", "FRED", fred("DFXARG3M086SBEA"), tf="yoy", risk=+1),
    I("pce_energy", "PCE 에너지", "inflation", "PCE 세부", "% YoY", "M", "FRED", fred("DNRGRG3M086SBEA"), tf="yoy", risk=+1),

    I("ism", "ISM 제조업 PMI", "macro", "미국 경기", "pt", "M", "ISM 보도자료(누적)",
      lambda: _history("ism"), dec=1, desc="50 이상 확장. 뉴스 헤드라인에서 매월 누적 수집"),
    I("ism_prices", "ISM 지불가격 지수", "macro", "미국 경기", "pt", "M", "ISM 보도자료(누적)",
      lambda: _history("ism_prices"), risk=+1, dec=1, desc="제조업 원가 압력. 60 이상이면 높은 수준"),
    I("cb_confidence", "소비자신뢰지수(컨퍼런스보드)", "macro", "미국 소비·심리", "pt", "M", "컨퍼런스보드(뉴스·수동 누적)",
      lambda: _history("cb_confidence"), risk=-1, dec=1,
      desc="1985=100. 낮을수록 소비 위축. 12월 92.2(예상 101.8). 뉴스·직접 입력으로 누적(이력이 짧아 백분위 신호는 쌓인 뒤 표시)"),
    I("cb_expectations", "소비자 기대지수(향후 6개월)", "macro", "미국 소비·심리", "pt", "M", "컨퍼런스보드(뉴스·수동 누적)",
      lambda: _history("cb_expectations"), risk=-1, dec=1,
      desc="80 아래가 지속되면 경기침체 경계 신호로 알려짐"),
    I("cb_labor_diff", "고용환경 격차(일자리 풍부−구하기 어려움)", "macro", "미국 소비·심리", "%p", "M", "컨퍼런스보드(수동 누적)",
      lambda: _history("cb_labor_diff"), risk=-1, dec=1,
      desc="'일자리가 풍부하다'는 응답 비중 − '구하기 어렵다'는 비중. 줄어들수록 노동시장 약화"),
    I("cb_income_net", "가계소득 순기대치", "macro", "미국 소비·심리", "%p", "M", "컨퍼런스보드(수동 누적)",
      lambda: _history("cb_income_net"), risk=-1, dec=1,
      desc="소득이 늘 것이라는 응답 − 줄 것이라는 응답. 2026-06 이전은 보도자료의 두 응답 비율을 뺀 계산값"),
    I("cb_infl_1y", "1년 기대인플레이션(컨퍼런스보드)", "macro", "미국 소비·심리", "%", "M", "컨퍼런스보드(수동 누적)",
      lambda: _history("cb_infl_1y"), risk=+1, dec=1,
      desc="향후 12개월 물가 상승률에 대한 가계 기대. 시장 기대(BEI)보다 높게 나오는 경향"),
    I("ism_new_orders", "ISM 제조업 신규주문", "macro", "미국 경기", "pt", "M", "ISM 보도자료(누적)",
      lambda: _history("ism_new_orders"), dec=1, desc="PMI 세부지수 중 가장 선행. 50 이상 확장"),
    I("ism_production", "ISM 제조업 생산", "macro", "미국 경기", "pt", "M", "ISM 보도자료(누적)",
      lambda: _history("ism_production"), dec=1, desc="50 이상 확장"),
    I("ism_employment", "ISM 제조업 고용", "macro", "미국 경기", "pt", "M", "ISM 보도자료(누적)",
      lambda: _history("ism_employment"), dec=1, desc="50 이상이면 고용 확대"),
    I("ism_services", "ISM 서비스업 PMI", "macro", "미국 경기", "pt", "M", "ISM 보도자료(누적)",
      lambda: _history("ism_services"), dec=1, desc="미국 GDP의 약 70%인 서비스업. 50 이상 확장"),
    I("ism_services_new_orders", "ISM 서비스업 신규주문", "macro", "미국 경기", "pt", "M", "ISM 보도자료(누적)",
      lambda: _history("ism_services_new_orders"), dec=1, desc="서비스업 수요 선행"),
    I("ism_services_employment", "ISM 서비스업 고용", "macro", "미국 경기", "pt", "M", "ISM 보도자료(누적)",
      lambda: _history("ism_services_employment"), dec=1, desc="50 아래면 서비스업 고용 위축"),
    I("ism_services_prices", "ISM 서비스업 지불가격", "macro", "미국 경기", "pt", "M", "ISM 보도자료(누적)",
      lambda: _history("ism_services_prices"), risk=+1, dec=1, desc="서비스 물가 압력. 60 이상이면 높음"),
    I("ppi_fd", "미국 PPI(최종수요)", "macro", "미국 물가", "% YoY", "M", "FRED", fred("PPIFIS"), tf="yoy", risk=+1,
      desc="생산자 단계 물가. 소비자물가(CPI·PCE)에 선행하는 경향"),
    I("ppi_core", "미국 근원 PPI(식품·에너지 제외)", "macro", "미국 물가", "% YoY", "M", "FRED", fred("PPIFES"), tf="yoy",
      risk=+1, desc="변동성 큰 식품·에너지를 뺀 생산자물가"),
    I("ppi_int", "미국 PPI(중간재·가공품)", "macro", "미국 물가", "% YoY", "M", "FRED", fred("WPSID61"), tf="yoy",
      risk=+1, desc="생산 과정 중간 단계 원가. 기업 마진 압박과 향후 소비재 가격 전가 신호"),
    I("philly", "필라델피아 연은 제조업", "macro", "미국 경기", "pt", "M", "FRED",
      fred("GACDFSA066MSFRBPHI"), dec=1, desc="ISM 선행 지역 서베이"),
    I("empire", "뉴욕 연은 제조업", "macro", "미국 경기", "pt", "M", "FRED",
      fred("GACDISA066MSFRBNY"), dec=1),
    I("prices_paid_reg", "지역연은 지불가격 평균", "macro", "미국 경기", "pt", "M", "FRED 계산",
      deps=["philly_pp", "empire_pp"], calc=avg_of("philly_pp", "empire_pp"), risk=+1, dec=1,
      proxy="ISM 지불가격(보조)", desc="필라델피아·뉴욕 연은 지불가격 평균"),
    I("oecd_cli_us", "OECD 미국 선행지수(CLI)", "macro", "미국 경기", "pt", "M", "FRED(OECD)",
      fred("USALOLITOAASTSAM"), dec=2, desc="미국판 '선행지수 순환변동치'. 100 위=평균 이상 성장, 방향=모멘텀"),
    I("recpro", "미국 침체확률(Chauvet-Piger)", "macro", "미국 경기", "%", "M", "FRED",
      fred("RECPROUSM156N"), risk=+1, dec=1,
      desc="고용·생산·소득·판매로 추정한 침체 중일 확률. 보통 20% 넘으면 주의, 50% 이상이면 침체 진입"),
    I("cfnai", "시카고 연은 국가활동지수(3개월 평균)", "macro", "미국 경기", "pt", "M", "FRED",
      fred("CFNAIMA3"), dec=2, desc="85개 실물지표 종합. −0.7 이하는 침체 신호"),
    I("unrate", "미국 실업률", "macro", "미국 경기", "%", "M", "FRED", fred("UNRATE"), risk=+1, dec=1),
    I("claims", "신규 실업수당 청구(4주 평균)", "macro", "미국 경기", "천건", "W", "FRED",
      lambda: S.fred("IC4WSA") / 1000, risk=+1, dec=0),
    I("real_retail", "실질 소매판매 증가율", "macro", "미국 소비·재고", "% YoY", "M", "FRED",
      fred("RRSFS"), tf="yoy", dec=1),
    I("retail_inv", "소매업체 재고 증가율", "macro", "미국 소비·재고", "% YoY", "M", "FRED",
      fred("RETAILIMSA"), tf="yoy", dec=1, desc="판매보다 재고가 빨리 늘면 생산 둔화 압력"),
    I("inv_sales", "소매 재고/판매 비율", "macro", "미국 소비·재고", "배", "M", "FRED",
      fred("RETAILIRSA"), risk=+1, dec=2),
    I("case_shiller", "케이스-쉴러 20개 도시 주택가격", "macro", "주택·자동차", "% YoY", "M", "FRED",
      fred("SPCS20RSA"), tf="yoy", dec=1),
    I("manheim", "맨하임 중고차 가격지수", "macro", "주택·자동차", "pt", "M", "Cox Automotive(누적)",
      lambda: _history("manheim"), dec=1, desc="CPI 중고차 항목을 2~3개월 선행"),
    I("used_car_cpi", "CPI 중고차", "macro", "주택·자동차", "% YoY", "M", "FRED",
      fred("CUSR0000SETA02"), tf="yoy", dec=1, proxy="맨하임 지수 보조"),
    I("imp_china", "미국 수입물가(중국산)", "macro", "무역 물가", "% YoY", "M", "FRED(BLS)",
      fred("CHNTOT"), tf="yoy", dec=1),
    I("china_ppi", "중국 생산자물가(PPI)", "macro", "무역 물가", "% YoY", "M", "뉴스 속보·수동·OECD",
      lambda: _china_ppi(), dec=1,
      desc="중국 국가통계국 발표(매월 9~10일경)를 뉴스 속보에서 추출해 매월 누적(Investing.com·수동 입력값 우선), 2022년까지는 OECD 자료. 일부 기간 빈칸 가능"),
    I("imp_ppi_ratio", "미국 수입물가(중국산) ÷ 중국 PPI", "macro", "무역 물가", "% YoY", "M", "계산",
      deps=["imp_china", "china_ppi"], calc=yoy_ratio("imp_china", "china_ppi"), risk=+1, dec=1,
      desc="+면 중국 출고가보다 미국 도착가가 더 오름 = 관세 등 비용을 미국이 부담"),
    I("kr_ca", "한국 경상수지", "macro", "한국", "$bn", "M", "한국은행 ECOS",
      lambda: S.ecos("301Y013", "M", item_name="경상수지") / 1000, risk=-1, dec=1,
      desc="월간 경상수지(ECOS 백만달러를 $bn으로 환산). 2026년 반도체 호황으로 매우 큰 흑자가 이어짐(실제 공표값)"),
    I("kr_cli", "한국 선행지수 순환변동치", "macro", "한국", "pt", "M", "한국은행 ECOS(통계청)",
      first_ok(lambda: S.ecos("901Y067", "M", item_name="선행지수순환변동치"),
               lambda: S.ecos("901Y067", "M", "I16E")), dec=1,
      desc="100 위 = 추세 이상. 방향(상승/하락)이 경기 전환을 6개월가량 선행"),
    I("kr_coi", "한국 동행지수 순환변동치", "macro", "한국", "pt", "M", "한국은행 ECOS(통계청)",
      lambda: S.ecos("901Y067", "M", item_name="동행지수순환변동치"), dec=1),

    # ================================================================ 환율·원자재
    I("usdkrw", "원/달러", "fx", "환율", "원", "D", "Yahoo/FRED",
      first_ok(yh("KRW=X"), fred("DEXKOUS")), risk=+1, dec=1),
    I("usdjpy", "엔/달러", "fx", "환율", "엔", "D", "Yahoo/FRED",
      first_ok(yh("JPY=X"), fred("DEXJPUS")), dec=2),
    I("eurusd", "달러/유로", "fx", "환율", "$", "D", "Yahoo/FRED",
      first_ok(yh("EURUSD=X"), fred("DEXUSEU")), dec=4),
    I("usdcny", "위안/달러", "fx", "환율", "위안", "D", "Yahoo/FRED",
      first_ok(yh("CNY=X"), fred("DEXCHUS")), dec=4),
    I("audchf", "호주달러/스위스프랑(AUD/CHF)", "fx", "환율", "CHF", "D", "Yahoo",
      yh("AUDCHF=X"), risk=-1, dec=4,
      desc="위험선호 지표. 호주달러(원자재·중국 경기에 민감한 위험자산 통화)를 안전통화인 스위스프랑으로 나눈 값. 내려가면 위험회피(안전통화 선호), 올라가면 위험선호."),
    I("dxy", "달러인덱스(DXY)", "fx", "환율", "pt", "D", "Yahoo",
      first_ok(yh("DX-Y.NYB"), fred("DTWEXBGS")), dec=2),
    I("wti", "WTI", "fx", "유가", "$/bbl", "D", "Yahoo/FRED",
      first_ok(yh("CL=F"), fred("DCOILWTICO")), dec=2),
    I("brent", "브렌트", "fx", "유가", "$/bbl", "D", "Yahoo/FRED",
      first_ok(yh("BZ=F"), fred("DCOILBRENTEU")), dec=2),
    I("dubai", "두바이유", "fx", "유가", "$/bbl", "M", "FRED(IMF)", fred("POILDUBUSDM"), dec=2,
      desc="월평균. 아시아(한국) 원유 도입 기준"),
    I("ho", "난방유/디젤(NY Harbor ULSD)", "fx", "정제유·마진", "$/gal", "D", "Yahoo", yh("HO=F"), dec=3),
    I("rbob", "휘발유(RBOB)", "fx", "정제유·마진", "$/gal", "D", "Yahoo", yh("RB=F"), dec=3),
    I("crack321", "3-2-1 크랙 스프레드", "fx", "정제유·마진", "$/bbl", "D", "계산",
      deps=["rbob", "ho", "wti"], calc=crack_321, dec=1, proxy="정제마진",
      desc="원유 3배럴 → 휘발유 2 + 디젤 1. 정유사 마진의 대표 지표"),
    I("diesel_crack", "디젤 크랙(ULSD − 브렌트)", "fx", "정제유·마진", "$/bbl", "D", "계산",
      deps=["ho", "brent"], calc=diesel_crack, dec=1),
    I("gold", "금", "fx", "기타 원자재", "$/oz", "D", "Yahoo", yh("GC=F"), dec=0),
    I("copper", "구리", "fx", "기타 원자재", "$/lb", "D", "Yahoo", yh("HG=F"), dec=3,
      desc="경기 민감 원자재"),
    # ---- 물가에 영향을 주는 주요 원자재 (일간은 Yahoo 선물, 월간은 FRED(IMF 월평균 / 미국 PPI))
    # ---- 주요국 실질실효환율(BIS 광의, 2020=100, 월간). 높을수록 통화가 물가 대비 고평가
    I("reer_kr", "한국 실질실효환율", "fx", "실질실효환율(BIS)", "지수(2020=100)", "M", "FRED(BIS)", fred("RBKRBIS"), dec=1,
      desc="교역상대국 물가 수준을 반영한 원화 가치. 100 위=고평가, 아래=저평가. 월간"),
    I("reer_jp", "일본 실질실효환율", "fx", "실질실효환율(BIS)", "지수(2020=100)", "M", "FRED(BIS)", fred("RBJPBIS"), dec=1,
      desc="엔의 실질 가치. 낮을수록 엔이 구매력 기준으로 저평가"),
    I("reer_cn", "중국 실질실효환율", "fx", "실질실효환율(BIS)", "지수(2020=100)", "M", "FRED(BIS)", fred("RBCNBIS"), dec=1),
    I("reer_us", "미국 실질실효환율", "fx", "실질실효환율(BIS)", "지수(2020=100)", "M", "FRED(BIS)", fred("RBUSBIS"), dec=1,
      desc="달러의 실질 가치. 높을수록 달러 고평가"),
    I("reer_eu", "유로존 실질실효환율", "fx", "실질실효환율(BIS)", "지수(2020=100)", "M", "FRED(BIS)", fred("RBXMBIS"), dec=1),
    I("krw_vs_dxy", "원화 상대지표(원/달러 ÷ 달러인덱스)", "fx", "원/달러 요인 분해", "원/pt", "D", "계산",
      deps=["usdkrw", "dxy"], calc=lambda d: (d["usdkrw"] / d["dxy"]).dropna(), dec=2,
      desc="상승=원화가 달러 외 주요 통화 대비로도 약해짐(원화 고유 약세), 하락=원화 고유 강세. 달러 전반의 강·약세 영향을 제거한 원화의 움직임"),
    I("reer_rel_us_kr", "실질가치 비율(미국÷한국 REER)", "fx", "원/달러 요인 분해", "%", "M", "계산",
      deps=["reer_us", "reer_kr"], calc=lambda d: (d["reer_us"] / d["reer_kr"] * 100).dropna(), dec=1,
      desc="100보다 높으면 달러가 원화보다 실질 기준으로 더 고평가. 하락 시 원화가 실질 가치를 회복 중"),
    I("silver", "은", "fx", "금속·광물", "$/oz", "D", "Yahoo", yh("SI=F"), dec=2, desc="귀금속이자 태양광·전자 산업용 수요"),
    I("aluminum", "알루미늄", "fx", "금속·광물", "$/톤", "D", "Yahoo(COMEX)/FRED(IMF)", first_ok(yh("ALI=F"), fred("PALUMUSDM")), dec=0,
      desc="에너지 집약 금속. 포장·자동차·건설 원가에 영향. 일간 선물(없으면 IMF 월평균)"),
    I("lithium", "리튬(대용: 리튬·배터리 ETF)", "fx", "금속·광물", "$", "D", "Yahoo", yh("LIT"), dec=2, proxy="LIT ETF",
      desc="리튬 현물·선물은 무료 일간 데이터가 없어 글로벌 리튬·배터리 기업 ETF로 대신합니다. 가격 방향 참고용"),
    I("steel_hrc", "미국 열연코일(HRC) 선물", "fx", "금속·광물", "$/톤", "D", "Yahoo", yh("HRC=F"), dec=0, desc="철강 가격의 대용 지표"),
    I("iron_scrap", "철스크랩(미국 PPI)", "fx", "금속·광물", "% YoY", "M", "FRED(BLS)", fred("WPU1012"), tf="yoy",
      desc="미국 생산자물가 중 철 및 강 스크랩. 전기로 제강 원료. 월간·전년비"),
    I("iron_ore", "철광석", "fx", "금속·광물", "$/톤", "M", "FRED(IMF)", fred("PIORECRUSDM"), dec=1, desc="중국 철강 수요의 바로미터(월평균)"),
    I("soybean", "대두", "fx", "농산물·식품", "¢/부셸", "D", "Yahoo", yh("ZS=F"), dec=1, risk=+1, desc="사료·식용유 원료"),
    I("corn", "옥수수", "fx", "농산물·식품", "¢/부셸", "D", "Yahoo", yh("ZC=F"), dec=1, risk=+1, desc="사료·에탄올 원료"),
    I("sugar", "설탕(11번)", "fx", "농산물·식품", "¢/lb", "D", "Yahoo", yh("SB=F"), dec=2, risk=+1, desc="가공식품·음료 원가"),
    I("wheat", "밀", "fx", "농산물·식품", "¢/부셸", "D", "Yahoo", yh("ZW=F"), dec=1, risk=+1),
    I("ammonia", "암모니아·질소비료(미국 PPI)", "fx", "비료·화학", "% YoY", "M", "FRED(BLS)",
      first_ok(fred("PCU325311325311"), fred("WPU065301")), tf="yoy", risk=+1,
      desc="암모니아는 무료 일간 시세가 없어 미국 질소질 비료 생산자물가로 대신합니다. 천연가스 가격과 연동. 월간·전년비", proxy="질소비료 PPI"),
    I("phosphate", "인·인산비료(미국 PPI)", "fx", "비료·화학", "% YoY", "M", "FRED(BLS)",
      first_ok(fred("PCU325312325312"), fred("PCU325312325312P")), tf="yoy", risk=+1,
      desc="인산 비료 생산자물가(DAP·인광석 가격이 반영). 식량 가격의 선행 요인. 월간·전년비", proxy="인산비료 PPI"),
    I("natgas", "천연가스(헨리허브)", "fx", "비료·화학", "$/MMBtu", "D", "Yahoo", yh("NG=F"), dec=2, risk=+1, desc="암모니아·질소비료의 핵심 원료"),
]

# 계산에만 쓰이는 숨은 시리즈 (대시보드에 표시 안 함)
HIDDEN = [
    I("cp3m", "3개월 CP", "liquidity", "_", "%", "M", "FRED", fred("CPN3M")),
    I("tb3m", "3개월 T-Bill", "liquidity", "_", "%", "D", "FRED", fred("DTB3")),
    I("hyg", "HYG", "credit", "_", "$", "D", "Yahoo", yh("HYG")),
    I("lqd", "LQD", "credit", "_", "$", "D", "Yahoo", yh("LQD")),
    I("ief", "IEF", "credit", "_", "$", "D", "Yahoo", yh("IEF")),
    I("eufn", "EUFN", "credit", "_", "$", "D", "Yahoo", yh("EUFN")),
    I("vgk", "VGK", "credit", "_", "$", "D", "Yahoo", yh("VGK")),
    I("de10y_m", "독일 10년(월평균)", "rates", "_", "%", "M", "FRED", fred("IRLTLT01DEM156N")),
    I("philly_pp", "필라델피아 지불가격", "macro", "_", "pt", "M", "FRED", fred("PPCDFSA066MSFRBPHI")),
    I("empire_pp", "뉴욕 지불가격", "macro", "_", "pt", "M", "FRED", fred("PPCDISA066MSFRBNY")),
]

# AI 신용리스크: 기업별
BIGTECH = [("MSFT", "Microsoft"), ("GOOGL", "Alphabet"), ("AMZN", "Amazon"),
           ("META", "Meta"), ("ORCL", "Oracle")]
NEOCLOUD = [("CRWV", "CoreWeave"), ("NBIS", "Nebius"), ("IREN", "IREN"),
            ("APLD", "Applied Digital")]  # Crusoe는 비상장 → 뉴스로만 추적

_AI_DD, _AI_VOL = [], []
for tk, nm in BIGTECH + NEOCLOUD:
    grp = "빅테크" if (tk, nm) in BIGTECH else "네오클라우드"
    k = tk.lower()
    HIDDEN.append(I(f"px_{k}", f"{nm} 주가", "ai", "_", "$", "D", "Yahoo", yh(tk)))
    _AI_DD.append(I(f"dd_{k}", f"{nm} 고점대비 낙폭", "ai", f"{grp}: 주가 낙폭(1년 고점 대비)", "%",
                        "D", "Yahoo 계산", deps=[f"px_{k}"],
                        calc=(lambda kk: lambda d: drawdown(d[f"px_{kk}"]))(k), risk=-1, dec=1,
                        proxy=f"{nm} 5Y CDS"))
    _AI_VOL.append(I(f"vol_{k}", f"{nm} 변동성(21일)", "ai", f"{grp}: 주가 변동성", "%",
                        "D", "Yahoo 계산", deps=[f"px_{k}"],
                        calc=(lambda kk: lambda d: realized_vol(d[f"px_{kk}"]))(k), risk=+1, dec=1,
                        proxy=f"{nm} 회사채 OAS",
                        desc="주식 변동성 상승은 신용 스프레드 확대와 동행"))

# 같은 묶음끼리 모이도록: 빅테크 낙폭 → 네오클라우드 낙폭 → 빅테크 변동성 → 네오클라우드 변동성
INDICATORS += sorted(_AI_DD, key=lambda m: not m["sub"].startswith("빅테크")) + sorted(_AI_VOL, key=lambda m: not m["sub"].startswith("빅테크"))

AI_COMPANIES = BIGTECH + NEOCLOUD

NEWS_QUERIES = {
    "ai_credit": [
        ("빅테크 회사채 발행", "(Oracle OR Meta OR Alphabet OR Amazon OR Microsoft) bond sale OR bond offering OR notes offering"),
        ("빅테크 CDS·스프레드", "(Oracle OR Meta OR CoreWeave) credit default swaps OR CDS OR spreads widen"),
        ("CoreWeave 부채·리파이낸싱", "CoreWeave debt OR notes OR loan OR refinancing"),
        ("Nebius·IREN·Applied Digital 자금조달", "(Nebius OR IREN OR \"Applied Digital\") convertible OR notes OR financing"),
        ("Crusoe 자금조달", "Crusoe data center financing OR debt OR loan"),
        ("GPU 담보대출", "GPU-backed loan OR GPU collateral OR GPU financing LTV"),
        ("데이터센터 프로젝트채·ABS", "data center bond OR ABS OR project finance spread"),
        ("AI 인프라 채권 발행 실패·연기", "AI data center bond pulled OR postponed OR weak demand OR struggles"),
    ],
    "europe": [
        ("프랑스 재정·국채", "France OAT spread OR French budget OR France rating"),
        ("프랑스 은행 신용", "BNP Paribas OR Societe Generale OR Credit Agricole CDS OR bonds OR spreads"),
    ],
    "japan": [("엔캐리·BOJ", "yen carry trade OR Bank of Japan rate OR JGB yields")],
    "auction": [("미 국채 입찰", "Treasury auction tail OR bid-to-cover OR weak demand")],
}

CB_FEEDS = {
    "FOMC": [("rss", "https://www.federalreserve.gov/feeds/press_monetary.xml"),
             ("news", "FOMC statement federal funds rate decision")],
    "ECB": [("rss", "https://www.ecb.europa.eu/rss/press.html"),
            ("news", "ECB monetary policy decision Lagarde rates")],
    "BOJ": [("news", "Bank of Japan monetary policy meeting decision Ueda")],
    "한국은행": [("news_ko", "한국은행 금융통화위원회 기준금리 결정")],
}


def _china_ppi() -> pd.Series:
    parts = []
    try:
        parts.append(_history("china_ppi"))
    except Exception:  # noqa: BLE001
        pass
    try:
        old = S.fred("CHNPIEATI01GYM")
        old.index = old.index + pd.offsets.MonthEnd(0)
        parts.append(old)
    except Exception:  # noqa: BLE001
        pass
    if not parts:
        raise RuntimeError("중국 PPI 자료 없음")
    s = pd.concat(parts)
    return s[~s.index.duplicated(keep="first")].sort_index()


def _yoy_if_index(s: pd.Series) -> pd.Series:
    """지수(대략 50 이상)면 전년비로 바꾸고, 이미 증감률이면 그대로."""
    s = s.dropna()
    if s.abs().median() > 40:
        return (s.pct_change(12) * 100).dropna()
    return s


def _softbank_merge():
    """DTCC 기반 일별 추정 + 보도·수동 입력(같은 날짜는 DTCC 값 우선, 빈 날짜만 보도·수동으로 채움)."""
    base = S.softbank_cds_dtcc()
    try:
        extra = _history_daily("softbank_cds")
        base = base.copy()
        for d, v in extra.items():
            if d not in base.index:
                base.loc[d] = v
    except Exception:  # noqa: BLE001
        pass
    return base.sort_index()


BREADTH_IDS = [  # 균등가중에 쓸 CPI·PCE 구성항목(FRED 월간 물가지수). 불러오지 못한 항목은 건너뜀
    "CUSR0000SACL1E", "CUSR0000SEHA", "CUSR0000SEHC", "CPIUFDSL", "CPIENGSL", "CPIMEDSL", "CUSR0000SAS4",
    "CUSR0000SETA01", "CUSR0000SETA02", "CUSR0000SETB", "CUSR0000SEHF01", "CUSR0000SEHF02", "CUSR0000SETG01",
    "CUSR0000SETE", "CPIAPPSL", "CPIRECSL", "CPIEDUSL", "CUSR0000SAM1", "CUSR0000SAM2", "CUSR0000SAH3",
    "CUSR0000SEHB", "CUSR0000SEGA", "CUSR0000SAF116", "CUSR0000SAF11",
    "DGDSRG3M086SBEA", "DSERRG3M086SBEA", "DFXARG3M086SBEA", "DNRGRG3M086SBEA",
]
_BR_CACHE = {}


def _breadth_levels():
    if "x" not in _BR_CACHE:
        ok, bad = {}, []
        for sid in BREADTH_IDS:
            try:
                x = S.fred(sid).dropna()
                x.index = x.index.to_period("M").to_timestamp()
                ok[sid] = x.groupby(level=0).last()
            except Exception:  # noqa: BLE001
                bad.append(sid)
        print(f"  [진단] Inflation Breadth 구성항목 {len(ok)}개 사용, 실패 {len(bad)}개: {bad}")
        _BR_CACHE["x"] = pd.concat(ok, axis=1)
    return _BR_CACHE["x"]


def _breadth_h(n, th=3.0):
    """n개월 상승률을 연율로 환산한 값이 th%를 넘는 항목의 비율(%)."""
    x = _breadth_levels()
    g = ((x / x.shift(n)) ** (12.0 / n) - 1) * 100
    cnt = g.notna().sum(axis=1)
    out = ((g > th).sum(axis=1) / cnt * 100)[cnt >= max(5, int(x.shape[1] * 0.7))]
    return out.dropna()


def _ann3(sid):
    """FRED 물가지수의 3개월 상승률을 연율(%)로 환산."""
    x = S.fred(sid)
    return ((x / x.shift(3)) ** 4 - 1).dropna() * 100


def _history_daily(name):
    import json
    import os
    p = os.path.join("docs", "history", f"{name}.json")
    if not os.path.exists(p):
        raise RuntimeError(f"{name} 누적 데이터 없음")
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    s = pd.Series({pd.Timestamp(k): v for k, v in d.items()}).sort_index()
    if s.empty:
        raise RuntimeError(f"{name} 누적 데이터 비어 있음")
    return s


def _history(name):
    import json
    import os
    p = os.path.join("docs", "history", f"{name}.json")
    if not os.path.exists(p):
        raise RuntimeError(f"{name} 누적 데이터 없음")
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    s = pd.Series({pd.Timestamp(k + "-01") + pd.offsets.MonthEnd(0): v for k, v in d.items()})
    if s.empty:
        raise RuntimeError(f"{name} 누적 데이터 비어 있음")
    return s.sort_index()

# ---------------------------------------------------------------- 한국 증시
for _id, _nm, _tk in [("kospi", "코스피", "^KS11"), ("sox", "필라델피아 반도체지수(SOX)", "^SOX"),
                      ("ewy", "EWY(한국 ETF)", "EWY"), ("spy", "SPY(미국 S&P500 ETF)", "SPY"),
                      ("spx", "S&P500", "^GSPC"), ("ixic", "나스닥 종합", "^IXIC"), ("ndx", "나스닥100(US Tech 100)", "^NDX"),
                      ("nvda", "NVIDIA", "NVDA")]:
    HIDDEN.append(I(f"px_{_id}", f"{_nm} 가격", "kr", "_", "pt", "D", "Yahoo", yh(_tk)))

INDICATORS += [
    I("kospi", "코스피", "kr", "지수", "pt", "D", "Yahoo", yh("^KS11"), dec=0),
    I("kospi_dd", "코스피 고점대비 낙폭", "kr", "지수", "%", "D", "Yahoo 계산", deps=["px_kospi"],
      calc=lambda d: drawdown(d["px_kospi"]), risk=-1, dec=1),
    I("vkospi", "VKOSPI(코스피 내재변동성)", "kr", "변동성", "pt", "D", "KRX 오픈API",
      first_ok(lambda: S.vkospi_krx(), lambda: S.naver_index("VKOSPI")), risk=+1, dec=1,
      desc="수집 경로가 막히면 아래 '실현변동성'을 대용으로 보세요"),
    I("kospi_rv", "코스피 변동성(21일 실현, VKOSPI 대용)", "kr", "변동성", "%", "D", "Yahoo 계산", deps=["px_kospi"],
      calc=lambda d: realized_vol(d["px_kospi"]), risk=+1, dec=1, proxy="VKOSPI",
      desc="VKOSPI는 무료 자동 수집이 어려워 실현변동성으로 대체"),
    I("sox", "필라델피아 반도체지수(SOX)", "kr", "반도체", "pt", "D", "Yahoo", yh("^SOX"), dec=0),
    I("sox_dd", "SOX 고점대비 낙폭", "kr", "반도체", "%", "D", "Yahoo 계산", deps=["px_sox"],
      calc=lambda d: drawdown(d["px_sox"]), risk=-1, dec=1,
      desc="코스피는 반도체 비중이 커서 SOX 낙폭이 선행·동행 신호로 쓰임"),
    I("ewy_spy", "EWY / SPY (한국 vs 미국 상대성과)", "kr", "자금 이동", "비율", "D", "Yahoo 계산",
      deps=["px_ewy", "px_spy"], calc=lambda d: (d["px_ewy"] / d["px_spy"]).dropna(), dec=4,
      desc="오르면 한국이 미국보다 강함(신흥국·한국으로 자금 이동), 내리면 반대"),
    I("kr_foreign", "외국인 주식 순매수(매수−매도, 월)", "kr", "수급", "억원", "M", "한국은행 ECOS",
      lambda: (S.ecos_find(["투자자별"], "외국인(매수)", "M") - S.ecos_find(["투자자별"], "외국인(매도)", "M")) / 100,
      dec=0, desc="월 단위 외국인 순매수(ECOS 투자자별 주식거래 거래대금, 백만원→억원 환산). 음수면 순매도. 일간 자료는 무료 자동 수집 불가"),
    I("softbank_cds", "소프트뱅크그룹 5년 CDS", "ai", "AI 투자 자금조달", "bp", "D", "뉴스 헤드라인(누적)·수동",
      first_ok(lambda: _softbank_merge(), lambda: _history_daily("softbank_cds")), risk=+1, dec=0,
      desc="소프트뱅크의 부도보험료(5년). DTCC 공개 CDS 체결 중앙값 기반 추정치(체결 1~3건인 날이 많아 변동이 큼)에 뉴스 보도치를 보태 사용. 오픈AI·스타게이트 투자 부담의 직접 신호"),
    I("dd_nvda", "NVIDIA 고점대비 낙폭", "ai", "빅테크: 주가 낙폭(1년 고점 대비)", "%", "D", "Yahoo 계산", deps=["px_nvda"],
      calc=lambda d: drawdown(d["px_nvda"]), risk=-1, dec=1),
    I("vol_nvda", "NVIDIA 변동성(21일)", "ai", "빅테크: 주가 변동성", "%", "D", "Yahoo 계산", deps=["px_nvda"],
      calc=lambda d: realized_vol(d["px_nvda"]), risk=+1, dec=1),
]


# 위험 방향 보정: 방향(risk)이 비어 있으면 백분위가 극단이어도 신호가 '중립'으로만 나온다.
# +1 = 값이 높을수록 위험(부담), -1 = 값이 낮을수록 위험(높으면 안정)
_RISK_FIX = {
    "ust2y": +1, "jgb2y": +1, "de10y": +1, "it10y": +1, "imp_china": +1, "dxy": +1,        # 금리·물가·달러 부담
    "ism": -1, "empire": -1, "philly": -1, "oecd_cli_us": -1, "real_retail": -1,          # 성장 지표: 높을수록 안정
    "kr_cli": -1, "kr_coi": -1,
    "steel_hrc": +1, "iron_scrap": +1, "dubai": +1, "used_car_cpi": +1,                  # 원가·물가 부담: 높을수록 부담
    "sofr_vol": +1,                                                                       # 레포 거래 급증 = 단기자금 압박
    "ism_new_orders": -1, "ism_production": -1, "ism_employment": -1, "ism_services_new_orders": -1, "ism_services_employment": -1,
    "ism_services_prices": +1,                                                            # ISM 세부: 신규주문·생산·고용은 낮을수록, 지불가격은 높을수록 부담
    "rrp": -1, "ism_services": -1, "sox": -1,                                             # 낮을수록 위험(완충 소진·성장 둔화·위험선호 약화)
}
for _m in INDICATORS:
    if _m["id"] in _RISK_FIX and not _m.get("risk"):
        _m["risk"] = _RISK_FIX[_m["id"]]
