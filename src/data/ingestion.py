"""
Data ingestion layer for market data feeds.
"""
import asyncio
import aiohttp
from datetime import datetime, timedelta
from typing import Dict, List, Optional, AsyncGenerator, Any
from dataclasses import dataclass
import yfinance as yf
import ccxt
from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS

from src.utils.logging import get_logger
from src.utils.exceptions import DataFeedException, DataValidationException
from src.utils.types import MarketData, TickData, TimeFrame
from config.settings import get_settings


@dataclass
class DataSource:
    """Data source configuration."""
    name: str
    provider: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    rate_limit: int = 100  # requests per minute
    timeout: int = 30


class MarketDataIngestion:
    """Main market data ingestion class."""
    
    def __init__(self):
        self.settings = get_settings()
        self.logger = get_logger("data.ingestion")
        self.data_sources = self._initialize_data_sources()
        self.influx_client = self._initialize_influxdb()
        self.write_api = self.influx_client.write_api(write_options=SYNCHRONOUS)
        
    def _initialize_data_sources(self) -> Dict[str, DataSource]:
        """Initialize data source configurations."""
        return {
            "yfinance": DataSource(
                name="Yahoo Finance",
                provider="yfinance",
                rate_limit=2000
            ),
            "alpha_vantage": DataSource(
                name="Alpha Vantage",
                provider="alpha_vantage",
                api_key=self.settings.market_data.alpha_vantage_key,
                base_url="https://www.alphavantage.co/query",
                rate_limit=5  # Free tier limit
            ),
            "polygon": DataSource(
                name="Polygon.io",
                provider="polygon",
                api_key=self.settings.market_data.polygon_key,
                base_url="https://api.polygon.io",
                rate_limit=1000
            ),
            "ccxt": DataSource(
                name="CCXT",
                provider="ccxt",
                rate_limit=100
            )
        }
    
    def _initialize_influxdb(self) -> InfluxDBClient:
        """Initialize InfluxDB client."""
        try:
            client = InfluxDBClient(
                url=self.settings.database.influxdb_url,
                token=self.settings.database.influxdb_token,
                org=self.settings.database.influxdb_org
            )
            # Test connection
            client.ping()
            self.logger.info("InfluxDB connection established")
            return client
        except Exception as e:
            self.logger.error(f"Failed to connect to InfluxDB: {e}")
            raise DataFeedException(f"InfluxDB connection failed: {e}")
    
    async def fetch_ohlcv_data(
        self, 
        symbol: str, 
        timeframe: TimeFrame, 
        start_date: datetime, 
        end_date: datetime,
        source: str = "yfinance"
    ) -> List[MarketData]:
        """Fetch OHLCV data for a symbol."""
        try:
            if source == "yfinance":
                return await self._fetch_yfinance_data(symbol, timeframe, start_date, end_date)
            elif source == "alpha_vantage":
                return await self._fetch_alpha_vantage_data(symbol, timeframe, start_date, end_date)
            elif source == "polygon":
                return await self._fetch_polygon_data(symbol, timeframe, start_date, end_date)
            else:
                raise DataFeedException(f"Unsupported data source: {source}")
        except Exception as e:
            self.logger.error(f"Failed to fetch OHLCV data for {symbol}: {e}")
            raise DataFeedException(f"Data fetch failed: {e}")
    
    async def _fetch_yfinance_data(
        self, 
        symbol: str, 
        timeframe: TimeFrame, 
        start_date: datetime, 
        end_date: datetime
    ) -> List[MarketData]:
        """Fetch data from Yahoo Finance."""
        try:
            # Convert timeframe to yfinance interval
            interval_map = {
                TimeFrame.MINUTE: "1m",
                TimeFrame.FIVE_MINUTE: "5m",
                TimeFrame.FIFTEEN_MINUTE: "15m",
                TimeFrame.THIRTY_MINUTE: "30m",
                TimeFrame.HOUR: "1h",
                TimeFrame.DAILY: "1d",
                TimeFrame.WEEKLY: "1wk",
                TimeFrame.MONTHLY: "1mo"
            }
            
            interval = interval_map.get(timeframe, "1d")
            
            # Fetch data
            ticker = yf.Ticker(symbol)
            hist = ticker.history(
                start=start_date,
                end=end_date,
                interval=interval
            )
            
            # Convert to MarketData objects
            market_data = []
            for timestamp, row in hist.iterrows():
                data = MarketData(
                    symbol=symbol,
                    timestamp=timestamp.to_pydatetime(),
                    open=row['Open'],
                    high=row['High'],
                    low=row['Low'],
                    close=row['Close'],
                    volume=int(row['Volume'])
                )
                market_data.append(data)
            
            self.logger.info(f"Fetched {len(market_data)} records for {symbol}")
            return market_data
            
        except Exception as e:
            self.logger.error(f"Yahoo Finance fetch failed for {symbol}: {e}")
            raise DataFeedException(f"Yahoo Finance error: {e}")
    
    async def _fetch_alpha_vantage_data(
        self, 
        symbol: str, 
        timeframe: TimeFrame, 
        start_date: datetime, 
        end_date: datetime
    ) -> List[MarketData]:
        """Fetch data from Alpha Vantage."""
        # Implementation for Alpha Vantage API
        # This would include proper rate limiting and error handling
        raise NotImplementedError("Alpha Vantage integration not yet implemented")
    
    async def _fetch_polygon_data(
        self, 
        symbol: str, 
        timeframe: TimeFrame, 
        start_date: datetime, 
        end_date: datetime
    ) -> List[MarketData]:
        """Fetch data from Polygon.io."""
        # Implementation for Polygon.io API
        # This would include proper rate limiting and error handling
        raise NotImplementedError("Polygon.io integration not yet implemented")
    
    async def stream_real_time_data(
        self, 
        symbols: List[str], 
        data_types: List[str] = ["trades", "quotes"]
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Stream real-time market data."""
        # This would implement WebSocket connections to various data providers
        # For now, we'll simulate with periodic data fetching
        while True:
            try:
                for symbol in symbols:
                    # Fetch latest data
                    latest_data = await self.fetch_latest_data(symbol)
                    if latest_data:
                        yield {
                            "symbol": symbol,
                            "data": latest_data,
                            "timestamp": datetime.now(),
                            "source": "yfinance"
                        }
                
                # Wait before next update
                await asyncio.sleep(1)  # 1 second update frequency
                
            except Exception as e:
                self.logger.error(f"Real-time data streaming error: {e}")
                await asyncio.sleep(5)  # Wait longer on error
    
    async def fetch_latest_data(self, symbol: str) -> Optional[MarketData]:
        """Fetch the latest data point for a symbol."""
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period="1d", interval="1m")
            
            if hist.empty:
                return None
            
            latest = hist.iloc[-1]
            return MarketData(
                symbol=symbol,
                timestamp=hist.index[-1].to_pydatetime(),
                open=latest['Open'],
                high=latest['High'],
                low=latest['Low'],
                close=latest['Close'],
                volume=int(latest['Volume'])
            )
        except Exception as e:
            self.logger.error(f"Failed to fetch latest data for {symbol}: {e}")
            return None
    
    def store_market_data(self, data: List[MarketData]) -> None:
        """Store market data in InfluxDB."""
        try:
            points = []
            for market_data in data:
                point = Point("market_data") \
                    .tag("symbol", market_data.symbol) \
                    .field("open", float(market_data.open)) \
                    .field("high", float(market_data.high)) \
                    .field("low", float(market_data.low)) \
                    .field("close", float(market_data.close)) \
                    .field("volume", market_data.volume) \
                    .time(market_data.timestamp)
                
                if market_data.bid is not None:
                    point.field("bid", float(market_data.bid))
                if market_data.ask is not None:
                    point.field("ask", float(market_data.ask))
                if market_data.bid_size is not None:
                    point.field("bid_size", market_data.bid_size)
                if market_data.ask_size is not None:
                    point.field("ask_size", market_data.ask_size)
                
                points.append(point)
            
            self.write_api.write(
                bucket=self.settings.database.influxdb_bucket,
                org=self.settings.database.influxdb_org,
                record=points
            )
            
            self.logger.info(f"Stored {len(points)} market data points")
            
        except Exception as e:
            self.logger.error(f"Failed to store market data: {e}")
            raise DataFeedException(f"Data storage failed: {e}")
    
    def validate_data(self, data: MarketData) -> bool:
        """Validate market data integrity."""
        try:
            # Check for required fields
            if not all([data.symbol, data.timestamp, data.open, data.high, data.low, data.close]):
                return False
            
            # Check price relationships
            if not (data.low <= data.open <= data.high and data.low <= data.close <= data.high):
                return False
            
            # Check for reasonable values
            if data.volume < 0 or data.open <= 0 or data.high <= 0 or data.low <= 0 or data.close <= 0:
                return False
            
            return True
            
        except Exception:
            return False
    
    async def cleanup(self):
        """Cleanup resources."""
        if hasattr(self, 'influx_client'):
            self.influx_client.close()
        self.logger.info("Data ingestion cleanup completed")


class NewsDataIngestion:
    """News and sentiment data ingestion."""
    
    def __init__(self):
        self.logger = get_logger("data.news")
        self.settings = get_settings()
    
    async def fetch_news_sentiment(self, symbols: List[str]) -> Dict[str, Any]:
        """Fetch news sentiment for symbols."""
        # Implementation for news sentiment analysis
        # This would integrate with news APIs and sentiment analysis models
        raise NotImplementedError("News sentiment integration not yet implemented")
    
    async def fetch_earnings_calendar(self, symbols: List[str]) -> List[Dict[str, Any]]:
        """Fetch earnings calendar for symbols."""
        # Implementation for earnings calendar data
        raise NotImplementedError("Earnings calendar integration not yet implemented")


class AlternativeDataIngestion:
    """Alternative data sources ingestion."""
    
    def __init__(self):
        self.logger = get_logger("data.alternative")
        self.settings = get_settings()
    
    async def fetch_social_sentiment(self, symbols: List[str]) -> Dict[str, Any]:
        """Fetch social media sentiment for symbols."""
        # Implementation for social media sentiment
        raise NotImplementedError("Social sentiment integration not yet implemented")
    
    async def fetch_economic_indicators(self) -> List[Dict[str, Any]]:
        """Fetch economic indicators."""
        # Implementation for economic data
        raise NotImplementedError("Economic indicators integration not yet implemented")
