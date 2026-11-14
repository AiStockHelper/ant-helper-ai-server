"""뉴스 기반 산업 ETF 로테이션의 '교체 주기'(1주·2주·3주·4주) 비교 백테스트.

같은 AI 가 같은 방식으로 판단하되 주기만 다르다.
  - 판단일 D 는 시작일(2025-07-07, 월요일)부터 7*k 일 간격. D 이후 첫 거래일 시가에 사서 다음 판단일 직전 마지막 거래일 종가에 판다(상위 3개 동일비중).
  - 뉴스는 [D-7k, D-1] 의 위키피디아 일자별 뉴스만 쓴다(판단일 당일 기사는 쓰지 않는다). 글자 예산은 기간에 비례한다.
  - 시작일은 AI 의 지식 시점(2025년 중반) 이후라 과거를 이미 아는 문제를 피한다.
  - 모든 주기를 같은 기간(60주 = 1·2·3·4 의 최소공배수 12주 × 5)으로 비교하고, 남는 끝부분까지 쓴 결과도 따로 본다.

사용
  python -m tools.sector_cadence_backtest build-days
  (AI 가 days_<조건>/<k>w/<날짜>.txt 를 읽고 dec_<조건>/<k>w/<날짜>.json 을 쓴다: {"us":[전체 코드 좋은 순], "kr":[...]})
  python -m tools.sector_cadence_backtest evaluate [--conds news nonews mom] [--perm 3000]
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from tools.news_sector_backtest import BENCH, ITEM_CHARS, PRIORITY, SIDE_COST, etf_meta, etf_prices, parse_day

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PREDICTION_DATA_DIR", ROOT / "data"))
STUDY = DATA / "news_study" / "cadence"
START = date(2025, 7, 7)
CADENCES = (1, 2, 3, 4)
COMMON_WEEKS = 60
TOP = 3
MOM_DAYS = 63


# ─────────────────────────── 판단일·기간 ───────────────────────────

def decision_dates(k: int, last_data: date, start: date = START) -> List[Tuple[date, date]]:
    """[(판단일 D_j, 다음 판단일 D_{j+1})]. 보유 기간이 데이터 끝 안에 완전히 들어오는 것만."""
    out = []
    j = 0
    while True:
        d0 = start + timedelta(days=7 * k * j)
        d1 = d0 + timedelta(days=7 * k)
        if d1 - timedelta(days=1) > last_data:
            break
        out.append((d0, d1))
        j += 1
    return out


def period_return(px: pd.DataFrame, d0: date, d1: date) -> Optional[float]:
    """D0 이후 첫 거래일 시가 → D1 직전 마지막 거래일 종가."""
    s = px[(px.index >= pd.Timestamp(d0)) & (px.index < pd.Timestamp(d1))]
    if len(s) < 1 or not (s["open"].iloc[0] > 0):
        return None
    return float(s["close"].iloc[-1] / s["open"].iloc[0] - 1)


def available(meta: pd.DataFrame, d0: date, bench: str) -> pd.DataFrame:
    cutoff = pd.Timestamp(d0) - pd.Timedelta(days=20)
    return meta[(meta["first_date"] <= cutoff) & (meta.index != bench)]


def last_data_date(px: Dict[str, Dict[str, pd.DataFrame]]) -> date:
    return min(px["us"][BENCH["us"]].index.max(), px["kr"][BENCH["kr"]].index.max()).date()


# ─────────────────────────── 뉴스 요약 ───────────────────────────

def digest(news: pd.DataFrame, d0: date, k: int) -> Tuple[str, int]:
    lo, hi = pd.Timestamp(d0 - timedelta(days=7 * k)), pd.Timestamp(d0 - timedelta(days=1))
    sub = news[(news["date"] >= lo) & (news["date"] <= hi)]
    scale = min(1.0, 7 * k / 30)
    cats: Dict[str, List[tuple]] = {}
    for d, t in zip(sub["date"], sub["text"]):
        for cat, items in parse_day(t).items():
            cats.setdefault(cat, []).extend((d.strftime("%m-%d"), x) for x in items)
    parts, n_items = [], 0
    for cat, budget in PRIORITY:
        items = cats.get(cat, [])
        budget = int(budget * scale)
        total = sum(min(len(t), ITEM_CHARS) + 8 for _, t in items)
        if total > budget and items:
            keep = max(1, int(len(items) * budget / total))
            pos = np.linspace(0, len(items) - 1, keep).round().astype(int)
            items = [items[i] for i in sorted(set(pos))]
        if items:
            n_items += len(items)
            parts.append(f"## {cat}\n" + "\n".join(f"{d} {x[:ITEM_CHARS]}" for d, x in items))
    return "\n\n".join(parts), n_items


def build_days() -> None:
    meta, px = etf_meta(), etf_prices()
    last = last_data_date(px)
    con = sqlite3.connect(f"file:{DATA / 'news_wiki.sqlite'}?mode=ro", uri=True)
    news = pd.read_sql_query("select date, text from news order by date", con)
    con.close()
    news["date"] = pd.to_datetime(news["date"])
    print(f"가격 데이터 끝: {last}, 뉴스 {news['date'].min().date()} ~ {news['date'].max().date()}")
    manifests = STUDY / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    for old in manifests.glob("*.txt"):
        old.unlink()
    for k in CADENCES:
        periods = decision_dates(k, last)
        for cond in ("news", "nonews"):
            (STUDY / f"days_{cond}" / f"{k}w").mkdir(parents=True, exist_ok=True)
            (STUDY / f"dec_{cond}" / f"{k}w").mkdir(parents=True, exist_ok=True)
        sizes = []
        for d0, d1 in periods:
            us = available(meta["us"], d0, BENCH["us"])
            kr = available(meta["kr"], d0, BENCH["kr"])
            lists = ("Available US sector ETFs: " + ", ".join(f"{s} ({n})" for s, n in zip(us.index, us["name"])) + "\n"
                     "Available Korea sector ETFs: " + ", ".join(f"{s} ({n})" for s, n in zip(kr.index, kr["name"])) + "\n")
            horizon = f"The next holding period is {k} week{'s' if k > 1 else ''} (until {d1 - timedelta(days=1)}); rank by expected RELATIVE performance over that period.\n"
            body, n_items = digest(news, d0, k)
            lo = d0 - timedelta(days=7 * k)
            head = f"NEWS DIGEST — events reported from {lo} to {d0 - timedelta(days=1)}. You are deciding at the market open of {d0}.\n"
            (STUDY / "days_news" / f"{k}w" / f"{d0}.txt").write_text(head + horizon + lists + "\n" + body + "\n", encoding="utf-8")
            (STUDY / "days_nonews" / f"{k}w" / f"{d0}.txt").write_text(
                f"NO NEWS PROVIDED — you are deciding at the market open of {d0}.\n" + horizon + lists, encoding="utf-8")
            sizes.append((len(body), n_items))
        s = np.array(sizes)
        print(f"{k}주: 판단 {len(periods)}회 ({periods[0][0]} ~ {periods[-1][0]}), 뉴스 글자 평균 {s[:, 0].mean():,.0f} 최대 {s[:, 0].max():,}, 항목 평균 {s[:, 1].mean():.0f}")
        per = 24
        for cond in ("news", "nonews"):
            days = [str(d0) for d0, _ in periods]
            size = per if cond == "news" else 75
            n = -(-len(days) // size)
            each = -(-len(days) // n)
            for i in range(n):
                (manifests / f"{cond}_{k}w_{i}.txt").write_text("\n".join(days[i * each:(i + 1) * each]) + "\n", encoding="utf-8")
    print("매니페스트:", sorted(p.name for p in manifests.glob("*.txt")))


# ─────────────────────────── 판단 읽기 ───────────────────────────

def load_dec(cond: str, k: int) -> Dict[date, dict]:
    out = {}
    for p in sorted((STUDY / f"dec_{cond}" / f"{k}w").glob("*.json")):
        try:
            out[date.fromisoformat(p.stem)] = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            print(f"  [경고] {p}: {exc}")
    return out


def momentum_order(px: Dict[str, pd.DataFrame], cands: List[str], d0: date) -> List[str]:
    score = {}
    for s in cands:
        c = px[s]["close"]
        c = c[c.index < pd.Timestamp(d0)]
        if len(c) > MOM_DAYS and c.iloc[-1 - MOM_DAYS] > 0:
            score[s] = c.iloc[-1] / c.iloc[-1 - MOM_DAYS] - 1
    return sorted(score, key=lambda s: -score[s])


# ─────────────────────────── 평가 ───────────────────────────

def summarize(arr: np.ndarray, weeks: float) -> dict:
    eq = np.cumprod(1 + arr)
    return {"총수익률%": (eq[-1] - 1) * 100, "연환산%": (eq[-1] ** (52.18 / weeks) - 1) * 100,
            "최대낙폭%": float(np.min(eq / np.maximum.accumulate(eq) - 1)) * 100, "주기승률%": float(np.mean(arr > 0)) * 100}


def run_one(mk: str, k: int, cond: str, periods: List[Tuple[date, date]], meta, px, dec, rng_seed: int, perm: int) -> Optional[dict]:
    rows = []
    for d0, d1 in periods:
        cands = [s for s in available(meta[mk], d0, BENCH[mk]).index if s in px[mk]]
        rets = {s: period_return(px[mk][s], d0, d1) for s in cands}
        rets = {s: r for s, r in rets.items() if r is not None}
        if len(rets) < 4:
            continue
        if cond == "mom":
            order = momentum_order(px[mk], list(rets), d0)
        else:
            if d0 not in dec:
                return None
            order = [str(x).upper() if mk == "us" else str(x) for x in dec[d0].get(mk, [])]
            order = [s for s in order if s in rets]
        order += [s for s in rets if s not in order]
        sel = order[:TOP]
        rank = {s: i for i, s in enumerate(order)}
        ic = pd.Series({s: -rank[s] for s in rets}).rank().corr(pd.Series(rets).rank())
        b = period_return(px[mk][BENCH[mk]], d0, d1)
        rows.append(dict(d0=d0, ret=float(np.mean([rets[s] for s in sel])), ew=float(np.mean(list(rets.values()))), bench=b if b is not None else 0.0,
                         sel=sel, ic=ic, pool=np.array(list(rets.values()))))
    if not rows:
        return None
    gross = np.array([r["ret"] for r in rows])
    ew = np.array([r["ew"] for r in rows])
    bench = np.array([r["bench"] for r in rows])
    net, prev = [], set()
    for r in rows:
        cur = set(r["sel"])
        turn = len(cur ^ prev) / (2 * TOP) if prev else 1.0
        net.append(r["ret"] - 2 * turn * SIDE_COST[mk])
        prev = cur
    net = np.array(net)
    switches = np.mean([len(set(a["sel"]) ^ set(b["sel"])) / (2 * TOP) for a, b in zip(rows, rows[1:])]) if len(rows) > 1 else 0.0
    ex = gross - ew
    n = len(rows)
    t = ex.mean() / (ex.std(ddof=1) / np.sqrt(n)) if n > 2 and ex.std(ddof=1) > 0 else float("nan")
    rng = np.random.default_rng(rng_seed)
    draws = np.array([np.mean([rng.choice(r["pool"], size=min(TOP, len(r["pool"])), replace=False).mean() - r["pool"].mean() for r in rows]) for _ in range(perm)])
    return dict(n=n, gross=gross, net=net, ew=ew, bench=bench, ic=float(np.nanmean([r["ic"] for r in rows])), t=t, p=float(np.mean(draws >= ex.mean())),
                excess=ex.mean() * 100, turnover=switches, sels=[s for r in rows for s in r["sel"]])


def evaluate(conds: List[str], perm: int) -> None:
    meta, px = etf_meta(), etf_prices()
    last = last_data_date(px)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    span_end = START + timedelta(days=7 * COMMON_WEEKS)
    print(f"가격 데이터 끝 {last} | 공통 구간 {START} ~ {span_end - timedelta(days=1)} ({COMMON_WEEKS}주) | 상위 {TOP}개 동일비중 | 비용 편도 US {SIDE_COST['us']:.2%} KR {SIDE_COST['kr']:.2%}")
    for mk in ("us", "kr"):
        for scope, limit in (("공통 60주", span_end), ("가능한 전체", None)):
            table, stat = {}, {}
            base = {}
            for k in CADENCES:
                periods = [(a, b) for a, b in decision_dates(k, last) if limit is None or b <= limit]
                weeks = len(periods) * k
                res = {c: run_one(mk, k, c, periods, meta, px, load_dec(c, k) if c != "mom" else {}, 7 + k, perm) for c in conds}
                if any(v is None for v in res.values()):
                    print(f"[{mk} {k}주] 판단 파일이 부족합니다: {[c for c, v in res.items() if v is None]}")
                    continue
                first = next(iter(res.values()))
                base[k] = (summarize(first["ew"], weeks), summarize(first["bench"], weeks))
                table[(f"{k}주", "전체 동일비중")] = base[k][0]
                table[(f"{k}주", f"지수 {BENCH[mk]}")] = base[k][1]
                for c, v in res.items():
                    table[(f"{k}주", f"[{c}] 비용 반영")] = summarize(v["net"], weeks) | {"비용전 연환산%": summarize(v["gross"], weeks)["연환산%"]}
                    stat[(f"{k}주", c)] = {"판단수": v["n"], "주당 초과%p(비용 전)": v["excess"] / k, "t값": v["t"], "순위상관(IC)": v["ic"], "무작위 대비 p": v["p"], "교체 비중": v["turnover"]}
            print(f"\n######## {mk.upper()} | {scope}")
            print(pd.DataFrame(table).T.round(1).to_string())
            print("-- 예측력(주당으로 환산해 주기끼리 비교)")
            print(pd.DataFrame(stat).T.round(3).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build-days", "evaluate"])
    ap.add_argument("--conds", nargs="+", default=["news", "nonews", "mom"])
    ap.add_argument("--perm", type=int, default=2000)
    a = ap.parse_args()
    if a.cmd == "build-days":
        build_days()
    else:
        evaluate(a.conds, a.perm)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
