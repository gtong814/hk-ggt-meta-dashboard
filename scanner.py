import os
import json
import time
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np
import yfinance as yf

os.makedirs("data", exist_ok=True)
GGT_CACHE_FILE = "data/ggt_list.csv"
OUTPUT_JSON = "data/meta_signals.json"

# 預設備用清單（僅在首次執行且無法連線 akshare 時使用）
FALLBACK_TICKERS = [
    ("0700.HK", "騰訊控股"), ("9988.HK", "阿里巴巴-W"), ("3690.HK", "美團-W"),
    ("1810.HK", "小米集團-W"), ("0941.HK", "中國移動"), ("1211.HK", "比亞迪股份"),
    ("9880.HK", "優必選"), ("2276.HK", "康耐特光學"), ("0020.HK", "商湯-W"),
    ("0522.HK", "ASMPT"), ("9660.HK", "地平線機器人-W"), ("1686.HK", "新意網集團")
]


def get_ggt_constituents() -> dict[str, str]:
    """取得港股通名單，回傳 {yf_ticker: 中文名稱}"""
    try:
        import akshare as ak
        df = ak.stock_hk_ggt_components_em()
        mapping = {}
        for _, row in df.iterrows():
            raw_code = str(row["代码"]).strip()
            name = str(row["名称"]).strip()
            if raw_code.isdigit():
                yf_code = f"{int(raw_code):04d}.HK"
                mapping[yf_code] = name
        if len(mapping) > 100:
            pd.DataFrame(list(mapping.items()), columns=["ticker", "name"]).to_csv(
                GGT_CACHE_FILE, index=False, encoding="utf-8-sig"
            )
            print(f"成功由 AkShare 更新港股通名單，共 {len(mapping)} 隻。")
            return mapping
    except Exception as e:
        print(f"AkShare 抓取失敗，改用本地緩存名單: {e}")

    if os.path.exists(GGT_CACHE_FILE):
        df = pd.read_csv(GGT_CACHE_FILE)
        print(f"讀取本地備份港股通名單，共 {len(df)} 隻。")
        return dict(zip(df["ticker"], df["name"]))

    return dict(FALLBACK_TICKERS)


def get_hsi_regime() -> dict:
    """判斷恒指市況，決定離場模式"""
    try:
        hsi = yf.Ticker("^HSI").history(period="6mo")
        close = hsi["Close"]
        ema20 = close.ewm(span=20, adjust=False).mean().iloc[-1]
        sma50 = close.rolling(50).mean().iloc[-1]
        curr = close.iloc[-1]
        prev = close.iloc[-2]
        chg_pct = (curr - prev) / prev * 100

        if curr > ema20 and curr > sma50:
            mode = "趁弱賣出 (趨勢牛市)"
            regime = "BULL"
        else:
            mode = "趁強賣出 (震盪/防守)"
            regime = "CHOPPY"

        return {
            "close": round(float(curr), 2),
            "chg_pct": round(float(chg_pct), 2),
            "ema20": round(float(ema20), 2),
            "sma50": round(float(sma50), 2),
            "regime": regime,
            "exit_mode": mode,
            "hsi_20d_ret": float((curr / close.iloc[-21] - 1) * 100) if len(close) > 21 else 0.0
        }
    except Exception as e:
        print(f"抓取恒指失敗: {e}")
        return {"close": 0, "chg_pct": 0, "regime": "UNKNOWN", "exit_mode": "請手動確認", "hsi_20d_ret": 0.0}


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift(1)).abs()
    lc = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def analyze_stock(ticker: str, name: str, df: pd.DataFrame, hsi_20d_ret: float) -> dict | None:
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).copy()
    if len(df) < 160:
        return None

    # 過濾極低流動性標的（近 20 日均成交額 < 1,000 萬港元）
    turnover_20d = (df["Close"] * df["Volume"]).rolling(20).mean().iloc[-1]
    if pd.isna(turnover_20d) or turnover_20d < 10_000_000:
        return None

    df["EMA10"] = df["Close"].ewm(span=10, adjust=False).mean()
    df["SMA10"] = df["Close"].rolling(10).mean()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["SMA20"] = df["Close"].rolling(20).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()
    df["SMA150"] = df["Close"].rolling(150).mean()
    df["VolSMA20"] = df["Volume"].rolling(20).mean()
    df["ATR14"] = calculate_atr(df, 14)

    latest = df.iloc[-1]
    prev = df.iloc[-2]
    atr = latest["ATR14"]
    if pd.isna(atr) or atr <= 0:
        return None

    # 1. 硬性趨勢過濾：多頭排列
    if not (latest["Close"] > latest["SMA50"] > latest["SMA150"] and latest["SMA50"] > df["SMA50"].iloc[-11]):
        return None

    # 2. 高量啟動偵測（過去 1~12 個交易日）
    lookback = df.iloc[-13:-1]
    bar_range = lookback["High"] - lookback["Low"]
    close_pos = np.where(bar_range > 0, (lookback["Close"] - lookback["Low"]) / bar_range, 0)

    ign_mask = (
        (lookback["Volume"] > 1.6 * lookback["VolSMA20"]) &
        ((lookback["Close"] - lookback["Close"].shift(1)) > 1.4 * lookback["ATR14"]) &
        (close_pos > 0.6) &
        (lookback["Close"] > lookback["Open"])
    )
    if not ign_mask.any():
        return None

    ign_date = lookback.index[ign_mask][-1]
    ign_row = df.loc[ign_date]

    # 3. 低量回調偵測（未跌破啟動日低點 + 縮量）
    if not (latest["Close"] > ign_row["Low"] and latest["Volume"] < 0.8 * latest["VolSMA20"]):
        return None

    # 計算啟動日 AVWAP
    since_ign = df.loc[ign_date:]
    hlc3 = (since_ign["High"] + since_ign["Low"] + since_ign["Close"]) / 3
    vol_sum = since_ign["Volume"].sum()
    avwap = (hlc3 * since_ign["Volume"]).sum() / vol_sum if vol_sum > 0 else np.nan

    # 4. M.E.T.A. 四大共振因子評分
    factors = []

    # (1) 10/20 MA 支撐帶
    ma10_top, ma10_bot = max(latest["EMA10"], latest["SMA10"]), min(latest["EMA10"], latest["SMA10"])
    ma20_top, ma20_bot = max(latest["EMA20"], latest["SMA20"]), min(latest["EMA20"], latest["SMA20"])
    if ((latest["Low"] <= ma10_top + 0.3 * atr and latest["Close"] >= ma10_bot - 0.3 * atr) or
        (latest["Low"] <= ma20_top + 0.3 * atr and latest["Close"] >= ma20_bot - 0.3 * atr)):
        factors.append("MA支撐帶")

    # (2) 橫向阻力互換 (S/R Flip)
    prior_high = df["High"].iloc[-60:-10].max()
    if abs(latest["Low"] - prior_high) <= 0.5 * atr and latest["Close"] >= prior_high - 0.3 * atr:
        factors.append("S/R互換")

    # (3) 啟動日 AVWAP 支撐
    if not pd.isna(avwap) and latest["Low"] <= avwap + 0.4 * atr and latest["Close"] >= avwap - 0.3 * atr:
        factors.append("AVWAP支撐")

    # (4) 止跌價格行為
    curr_range = latest["High"] - latest["Low"]
    body = abs(latest["Close"] - latest["Open"])
    lower_wick = min(latest["Close"], latest["Open"]) - latest["Low"]
    is_inside = latest["High"] < prev["High"] and latest["Low"] > prev["Low"]
    is_hammer = lower_wick > body * 1.5 and curr_range > 0 and (latest["Close"] - latest["Low"]) / curr_range > 0.5
    is_tight = curr_range < 0.65 * atr
    if is_inside or is_hammer or is_tight:
        factors.append("止跌PA")

    score = len(factors)
    if score < 2:
        return None

    # 5. 買點、止損與相對強勢 (RS)
    trigger_price = float(latest["High"])
    stop_loss = float(latest["Low"] - 0.2 * atr)
    if (trigger_price - stop_loss) > 1.5 * atr or trigger_price <= 0:
        return None

    risk_pct = (trigger_price - stop_loss) / trigger_price * 100
    chg_pct = (latest["Close"] - prev["Close"]) / prev["Close"] * 100
    vol_ratio = latest["Volume"] / latest["VolSMA20"]
    stock_20d_ret = (latest["Close"] / df["Close"].iloc[-21] - 1) * 100
    rs_vs_hsi = stock_20d_ret - hsi_20d_ret

    # TradingView 代號 (去掉前置 0)
    tv_num = str(int(ticker.replace(".HK", "")))

    return {
        "ticker": ticker,
        "tv_symbol": f"HKEX:{tv_num}",
        "name": name,
        "close": round(float(latest["Close"]), 2),
        "chg_pct": round(float(chg_pct), 2),
        "meta_score": score,
        "factors": factors,
        "trigger_price": round(trigger_price, 2),
        "stop_loss": round(stop_loss, 2),
        "risk_pct": round(float(risk_pct), 2),
        "vol_ratio": round(float(vol_ratio), 2),
        "rs_vs_hsi": round(float(rs_vs_hsi), 2),
        "ign_date": ign_date.strftime("%Y-%m-%d"),
        "turnover_m": round(float(turnover_20d / 1e6), 1)
    }


def main():
    hkt = timezone(timedelta(hours=8))
    now_str = datetime.now(hkt).strftime("%Y-%m-%d %H:%M HKT")

    hsi_info = get_hsi_regime()
    constituents = get_ggt_constituents()
    tickers = list(constituents.keys())

    results = []
    batch_size = 80

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        print(f"正在下載第 {i + 1} ~ {min(i + batch_size, len(tickers))} 隻股票...")
        try:
            data = yf.download(
                batch, period="1y", group_by="ticker",
                auto_adjust=True, threads=True, progress=False
            )
            for t in batch:
                try:
                    stock_df = data if len(batch) == 1 else data[t]
                    res = analyze_stock(t, constituents[t], stock_df, hsi_info["hsi_20d_ret"])
                    if res:
                        results.append(res)
                except Exception:
                    continue
        except Exception as e:
            print(f"批次下載異常: {e}")
        time.sleep(1)

    results.sort(key=lambda x: (-x["meta_score"], -x["rs_vs_hsi"], x["risk_pct"]))

    payload = {
        "updated_at": now_str,
        "total_scanned": len(tickers),
        "hsi": hsi_info,
        "signals": results
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"掃描完成！共篩選出 {len(results)} 隻 M.E.T.A. 候選股。")


if __name__ == "__main__":
    main()
