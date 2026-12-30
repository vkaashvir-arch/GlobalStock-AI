
import asyncio
import json
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

NSE_URL = "https://mcp.nseindia.in/cmmkt/mcp"

async def fetch_quotes(symbols):
    results = []

    async with streamable_http_client(NSE_URL) as streams:
        async with ClientSession(streams[0], streams[1]) as session:
            await session.initialize()

            for symbol in symbols:
                try:
                    response = await session.call_tool(
                        "cm_get_stock_quote",
                        arguments={"symbol": symbol}
                    )

                    if getattr(response, "is_error", getattr(response, "is_error", False)):
                        raise RuntimeError("NSE returned an error")

                    data = None
                    for item in response.content:
                        if hasattr(item, "text"):
                            try:
                                data = json.loads(item.text)
                                break
                            except json.JSONDecodeError:
                                continue

                    if not isinstance(data, dict):
                        raise ValueError("Unexpected quote format")

                    stock = data.get("stock", data)

                    results.append({
                        "Symbol": symbol,
                        "Price": stock.get("lastTradedPrice"),
                        "Volume": stock.get("volume"),
                        "Change %": stock.get("perChange"),
                        "Timestamp": stock.get("latestTimestamp"),
                        "Status": "Received"
                    })

                except Exception as e:
                    results.append({
                        "Symbol": symbol,
                        "Status": f"Unavailable: {e}"
                    })

    return results

def get_quotes(symbols):
    return asyncio.run(fetch_quotes(symbols))
