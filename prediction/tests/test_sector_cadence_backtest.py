"""산업 ETF 교체 주기 비교 백테스트: 판단일·보유 기간·뉴스 윈도우가 미래 정보를 쓰지 않는지 확인한다."""
from datetime import date

import pandas as pd

from tools.sector_cadence_backtest import decision_dates, digest, period_return


def test_decision_dates_step_by_k_weeks_and_stop_before_the_data_end():
    p = decision_dates(2, date(2025, 8, 31))
    assert [d0 for d0, _ in p] == [date(2025, 7, 7), date(2025, 7, 21), date(2025, 8, 4), date(2025, 8, 18)]
    assert p[-1][1] == date(2025, 9, 1)                         # 마지막 보유 기간이 데이터 끝(8/31) 안에 완전히 들어온다
    assert all(a[1] == b[0] for a, b in zip(p, p[1:]))        # 보유 기간이 빈틈·겹침 없이 이어진다
    assert decision_dates(4, date(2025, 8, 30)) == [(date(2025, 7, 7), date(2025, 8, 4))]


def test_period_return_buys_the_open_of_the_first_day_and_sells_the_close_before_the_next_decision():
    idx = pd.to_datetime(["2025-07-07", "2025-07-08", "2025-07-14", "2025-07-15"])
    px = pd.DataFrame({"open": [100, 101, 110, 120], "close": [101, 105, 112, 130]}, index=idx)
    assert abs(period_return(px, date(2025, 7, 7), date(2025, 7, 14)) - 0.05) < 1e-9       # 7/7 시가 100 → 7/8 종가 105
    assert abs(period_return(px, date(2025, 7, 14), date(2025, 7, 21)) - (130 / 110 - 1)) < 1e-9
    assert period_return(px, date(2025, 7, 20), date(2025, 7, 27)) is None


def test_digest_uses_only_the_k_weeks_before_the_decision_day():
    text = lambda t: f"[Business and economy]\n- {t}\n"
    news = pd.DataFrame({"date": pd.to_datetime(["2025-06-29", "2025-06-30", "2025-07-06", "2025-07-07", "2025-07-08"]),
                         "text": [text("too old"), text("in window start"), text("in window end"), text("decision day"), text("future")]})
    body, n = digest(news, date(2025, 7, 7), 1)
    assert "in window start" in body and "in window end" in body
    assert "too old" not in body and "decision day" not in body and "future" not in body
    assert n == 2
