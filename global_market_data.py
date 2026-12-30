"""Read-only global market research data via yfinance (unofficial, possibly delayed)."""
import pandas as pd
import yfinance as yf

MARKET_GROUPS = {
    'US stocks': ['AAPL', 'MSFT', 'NVDA', 'AMZN', 'GOOGL', 'TSLA'],
    'Europe': ['ASML.AS', 'SAP.DE', 'SHEL.L', 'HSBA.L'],
    'Asia': ['7203.T', '9984.T', '0700.HK', '005930.KS'],
    'India': ['RELIANCE.NS', 'TCS.NS', 'INFY.NS'],
    'Commodities futures': ['GC=F', 'SI=F', 'CL=F', 'NG=F', 'HG=F'],
    'Global indices': ['^GSPC', '^IXIC', '^DJI', '^N225', '^FTSE', '^GDAXI', '^NSEI'],
    'Forex': ['USDINR=X', 'EURUSD=X', 'GBPUSD=X'],
}

def get_global_history(symbol, period='1mo'):
    """Return OHLCV history, or raise an error when no data is available."""
    symbol = str(symbol).strip().upper()
    if not symbol:
        raise ValueError('Enter a ticker symbol.')
    data = yf.Ticker(symbol).history(period=period, auto_adjust=False, timeout=15)
    if data.empty:
        raise ValueError(f'No data returned for {symbol}. Check the ticker or try later.')
    return data.reset_index()
