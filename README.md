# 매크로 대시보드

국내외 매크로 지표 약 100개를 매일 자동으로 모아 그래프·표·경기순환 판단으로 보여주는 개인용 대시보드입니다.

- **화면:** `https://<내 GitHub 아이디>.github.io/<리포 이름>/`
- **자동 업데이트:** 매일 07:30, 19:00 (한국시간)에 GitHub Actions가 실행
- **수동 업데이트:** 리포의 Actions 탭 → "매크로 데이터 업데이트" → Run workflow

## 처음 설정 (한 번만)

1. **API 키 두 개 발급 (무료)**
   - FRED (선택): https://fredaccount.stlouisfed.org 가입 → My Account → API Keys → Request API Key. 없으면 웹 CSV 다운로드로 대신하지만, 키가 있으면 더 안정적
   - 한국은행 ECOS: https://ecos.bok.or.kr/api 가입 → 인증키 신청
2. **키 등록:** 리포 Settings → Secrets and variables → Actions → New repository secret
   - 이름 `FRED_API_KEY`, 값: FRED 키
   - 이름 `ECOS_API_KEY`, 값: ECOS 키
3. **화면 공개 설정:** Settings → Pages → Source: *Deploy from a branch* → Branch: `main`, 폴더 `/docs` → Save
4. **첫 실행:** Actions 탭 → (처음이면 "I understand… enable" 클릭) → 매크로 데이터 업데이트 → Run workflow
5. 3~5분 뒤 화면 주소를 열면 끝. 휴대폰 홈 화면에 추가해 두면 편합니다.

## 구성

| 파일 | 역할 |
|---|---|
| `collector/indicators.py` | 지표 목록 (지표 추가·삭제는 여기서) |
| `collector/sources.py` | 데이터 출처별 수집 코드 |
| `collector/analysis.py` | 요약표, 경기순환 위치, 자동 해석 |
| `collector/collect.py` | 매일 실행되는 메인 프로그램 → `docs/data.json` |
| `docs/index.html` | 대시보드 화면 |
| `docs/history/` | ISM·맨하임처럼 뉴스에서 매월 누적하는 지표 |
| `manual/boj_policy_rate.csv` | 일본은행 API가 막힐 때 쓰는 정책금리 예비 자료 |

## 경기순환 판단 방법

- **미국:** 시카고 연은 활동지수, ISM·지역 연은 제조업, 실질 소매판매, 실업률 변화, 실업수당 청구, 10Y-3M 금리차를 표준화해 평균 → *성장 수준*. 3개월 변화 → *모멘텀*.
  수준(+)·모멘텀(+) 확장 / 수준(+)·모멘텀(−) 둔화 / 수준(−)·모멘텀(−) 수축 / 수준(−)·모멘텀(+) 회복
- **한국:** 선행지수 순환변동치의 100 대비 수준과 3개월 방향.
- **보조:** 금융 스트레스(HY OAS·NFCI·MOVE·VIX·SOFR−IORB·엔 변동성의 5년 백분위), 물가 방향, 순유동성, 침체 경고등(금리차 역전·삼의 법칙·HY 급등·CFNAI).

## 유료 지표 대신 쓰는 대용 지표

| 원래 지표 (유료) | 대용 (무료) |
|---|---|
| CDX HY / IG 5Y | HYG/IEF, LQD/IEF 가격 비율 |
| iTraxx Europe Senior Financials | 유럽 금융주 ETF ÷ 유럽 증시 ETF, 유로 HY OAS |
| 프랑스 국가 CDS | 프랑스−독일 10년 스프레드 |
| 프랑스 3대 은행 CDS·은행채 스프레드 | 주가, 21일 변동성 |
| USD/JPY 1M 내재변동성 / 위험반전 | 1개월 실현변동성 / CFTC 엔 선물 투기적 순포지션 |
| 빅테크·네오클라우드 CDS·회사채 OAS | 1년 고점대비 낙폭, 21일 변동성 + 뉴스 |
| GPU 담보대출 조건, 프로젝트채, 채권 발행 성공·실패 | Google News 헤드라인 수집 |
| 정제마진 | 3-2-1 크랙, 디젤 크랙 |
