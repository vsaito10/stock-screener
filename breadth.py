"""
Market Breadth — % de ações de um índice acima da Média Móvel de N períodos.
"""
import yfinance as yf
import pandas as pd


def fetch_pct_above_ma(tickers, period="2y", ma_window=200):
    """
    Baixa cotações diárias e calcula, para cada data, o percentual de ações
    do conjunto fornecido que estão acima da média móvel de N períodos.

    Args:
        tickers: lista/tupla de tickers (strings).
        period: período do yfinance ("1y", "2y", "5y", "max", ...). Deve ser
                grande o suficiente para incluir ma_window períodos antes da
                janela que se deseja exibir.
        ma_window: janela da média móvel (default 200).

    Returns:
        pct (pd.Series):         % de ações acima da MM, indexado por data.
        count_above (pd.Series): número de ações acima da MM em cada data.
        count_total (pd.Series): número de ações com MM válida em cada data.
    """
    tickers_str = " ".join(tickers)
    raw = yf.download(
        tickers_str,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )

    empty = (pd.Series(dtype=float), pd.Series(dtype="Int64"), pd.Series(dtype="Int64"))
    if raw is None or raw.empty:
        return empty

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" not in raw.columns.get_level_values(0):
            return empty
        closes = raw["Close"]
    else:
        if "Close" not in raw.columns:
            return empty
        closes = raw[["Close"]]

    closes = closes.dropna(axis=1, how="all")
    if closes.empty:
        return empty

    ma = closes.rolling(window=ma_window, min_periods=ma_window).mean()
    above = closes > ma
    valid = ma.notna() & closes.notna()

    count_above = above.where(valid).sum(axis=1).astype(float)
    count_total = valid.sum(axis=1).astype(float)

    # Mascara denominador para evitar ZeroDivisionError quando nenhum
    # ticker tem MM válida em uma data (ex.: início do histórico).
    denom = count_total.where(count_total > 0)
    pct = (count_above / denom * 100).dropna()

    return (
        pct,
        count_above.loc[pct.index].astype(int),
        count_total.loc[pct.index].astype(int),
    )
