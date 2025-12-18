import os
import sys
import time
import json
import asyncio
import sqlite3
import logging
import signal
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum

import ccxt
import pandas as pd
import numpy as np
import ta
from ta.momentum import RSIIndicator, StochRSIIndicator
from ta.trend import EMAIndicator, MACD, ADXIndicator
from ta.volatility import AverageTrueRange, BollingerBands
from telegram import Bot
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from colorama import init, Fore, Style
from dotenv import load_dotenv

# Initialize colorama for colored output
init(autoreset=True)

# ================= LOAD .ENV =================
load_dotenv()

def get_env_var(name, default=None, required=False):
    """Get environment variable with optional default"""
    val = os.getenv(name)
    if required and not val:
        raise ValueError(f"❌ Missing required environment variable: {name}")
    return val if val is not None else default

# Required environment variables
TELEGRAM_TOKEN = get_env_var("TELEGRAM_TOKEN", required=True)
CHAT_IDS = [int(x.strip()) for x in get_env_var("CHAT_IDS", required=True).split(",")]
MEXC_API_KEY = get_env_var("MEXC_API_KEY", required=True)
MEXC_API_SECRET = get_env_var("MEXC_API_SECRET", required=True)

# Optional environment variables with defaults
OPENAI_API_KEY = get_env_var("OPENAI_API_KEY", "")
SCAN_INTERVAL = int(get_env_var("SCAN_INTERVAL", "300"))
MIN_CONFIRMATIONS = int(get_env_var("MIN_CONFIRMATIONS", "3"))
COOLDOWN_MINUTES = int(get_env_var("COOLDOWN_MINUTES", "60"))
DAILY_SUMMARY_HOUR = int(get_env_var("DAILY_SUMMARY_HOUR", "23"))
MAX_SYMBOLS = int(get_env_var("MAX_SYMBOLS", "50"))
MIN_VOLUME_USDT = float(get_env_var("MIN_VOLUME_USDT", "100000"))
RISK_PERCENT = float(get_env_var("RISK_PERCENT", "1.0"))
MAX_CONCURRENT_TRADES = int(get_env_var("MAX_CONCURRENT_TRADES", "5"))
STOP_LOSS_ATR = float(get_env_var("STOP_LOSS_ATR", "1.5"))
TAKE_PROFIT_ATR = float(get_env_var("TAKE_PROFIT_ATR", "3.0"))
PAPER_TRADING = get_env_var("PAPER_TRADING", "true").lower() == "true"
ENABLE_AI = get_env_var("ENABLE_AI", "false").lower() == "true"
TIMEFRAMES = get_env_var("TIMEFRAMES", "5m,15m,1h").split(",")
PRIMARY_TIMEFRAME = get_env_var("PRIMARY_TIMEFRAME", "15m")

# ================= LOGGING =================

class ColoredFormatter(logging.Formatter):
    """Custom formatter with colors"""
    
    COLORS = {
        'DEBUG': Fore.CYAN,
        'INFO': Fore.GREEN,
        'WARNING': Fore.YELLOW,
        'ERROR': Fore.RED,
        'CRITICAL': Fore.RED + Style.BRIGHT
    }
    
    def format(self, record):
        log_color = self.COLORS.get(record.levelname, Fore.WHITE)
        message = super().format(record)
        return f"{log_color}{message}{Style.RESET_ALL}"

def setup_logging():
    """Configure logging"""
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # Console handler with colors
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = ColoredFormatter('%(asctime)s - %(levelname)s - %(message)s')
    console.setFormatter(formatter)
    logger.addHandler(console)
    
    # File handler
    file_handler = logging.FileHandler('trading_bot.log')
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)
    
    return logger

logger = setup_logging()

# ================= DATABASE =================

class Database:
    """Simple SQLite database for trades"""
    
    def __init__(self):
        self.conn = sqlite3.connect('trading_bot.db', check_same_thread=False)
        self.init_db()
    
    def init_db(self):
        """Initialize database tables"""
        cursor = self.conn.cursor()
        
        # Signals table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                signal TEXT NOT NULL,
                entry_price REAL,
                stop_loss REAL,
                take_profit REAL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                indicators TEXT,
                timeframe TEXT,
                rsi REAL,
                volume REAL,
                status TEXT DEFAULT 'active'
            )
        ''')
        
        # Trades table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                signal_id INTEGER,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                entry_price REAL NOT NULL,
                exit_price REAL,
                exit_reason TEXT,
                pnl_percent REAL,
                entry_time DATETIME DEFAULT CURRENT_TIMESTAMP,
                exit_time DATETIME,
                stop_loss REAL,
                take_profit REAL
            )
        ''')
        
        self.conn.commit()
    
    def save_signal(self, symbol, signal, entry, sl, tp, indicators, timeframe, rsi, volume):
        """Save signal to database"""
        cursor = self.conn.cursor()
        cursor.execute('''
            INSERT INTO signals 
            (symbol, signal, entry_price, stop_loss, take_profit, indicators, timeframe, rsi, volume)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (symbol, signal, entry, sl, tp, json.dumps(indicators), timeframe, rsi, volume))
        self.conn.commit()
        return cursor.lastrowid
    
    def save_trade(self, signal_id, symbol, side, entry, sl, tp):
        """Save trade to database"""
        cursor = self.conn.cursor()
        cursor.execute('''
            INSERT INTO trades 
            (signal_id, symbol, side, entry_price, stop_loss, take_profit)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (signal_id, symbol, side, entry, sl, tp))
        self.conn.commit()
        return cursor.lastrowid
    
    def update_trade(self, trade_id, exit_price, reason, pnl):
        """Update trade with exit info"""
        cursor = self.conn.cursor()
        cursor.execute('''
            UPDATE trades 
            SET exit_price = ?, exit_reason = ?, pnl_percent = ?, exit_time = CURRENT_TIMESTAMP
            WHERE id = ?
        ''', (exit_price, reason, pnl, trade_id))
        self.conn.commit()
    
    def get_daily_stats(self):
        """Get today's trading stats"""
        cursor = self.conn.cursor()
        today = datetime.now().strftime('%Y-%m-%d')
        
        cursor.execute('''
            SELECT 
                COUNT(*) as total,
                SUM(CASE WHEN pnl_percent > 0 THEN 1 ELSE 0 END) as wins,
                SUM(CASE WHEN pnl_percent <= 0 THEN 1 ELSE 0 END) as losses,
                AVG(pnl_percent) as avg_pnl,
                SUM(pnl_percent) as total_pnl
            FROM trades 
            WHERE DATE(entry_time) = ?
        ''', (today,))
        
        result = cursor.fetchone()
        if result and result[0]:
            return {
                'total': result[0],
                'wins': result[1] or 0,
                'losses': result[2] or 0,
                'win_rate': (result[1] / result[0] * 100) if result[0] else 0,
                'avg_pnl': result[3] or 0,
                'total_pnl': result[4] or 0
            }
        return {'total': 0, 'wins': 0, 'losses': 0, 'win_rate': 0, 'avg_pnl': 0, 'total_pnl': 0}

# ================= EXCHANGE =================

class ExchangeManager:
    """Manages exchange connections"""
    
    def __init__(self):
        self.exchange = ccxt.mexc({
            'apiKey': MEXC_API_KEY,
            'secret': MEXC_API_SECRET,
            'enableRateLimit': True,
            'options': {'defaultType': 'spot'}
        })
        logger.info("✅ Connected to MEXC exchange")
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((ccxt.NetworkError, ccxt.ExchangeError))
    )
    async def fetch_ohlcv(self, symbol, timeframe='15m', limit=200):
        """Fetch OHLCV data"""
        try:
            ohlcv = await asyncio.to_thread(
                self.exchange.fetch_ohlcv, symbol, timeframe, limit
            )
            df = pd.DataFrame(
                ohlcv, 
                columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
            )
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            return df
        except Exception as e:
            logger.error(f"Error fetching {symbol}: {e}")
            return pd.DataFrame()
    
    async def fetch_ticker(self, symbol):
        """Fetch ticker data"""
        try:
            return await asyncio.to_thread(self.exchange.fetch_ticker, symbol)
        except Exception as e:
            logger.error(f"Error fetching ticker {symbol}: {e}")
            return None
    
    def get_tradeable_symbols(self):
        """Get list of tradeable symbols"""
        try:
            markets = self.exchange.load_markets()
            symbols = []
            
            for symbol, market in markets.items():
                if market['quote'] == 'USDT' and market['active']:
                    # Check volume
                    try:
                        ticker = self.exchange.fetch_ticker(symbol)
                        if ticker.get('quoteVolume', 0) >= MIN_VOLUME_USDT:
                            symbols.append(symbol)
                    except:
                        continue
            
            # Sort by volume and limit
            symbols = sorted(symbols, key=lambda x: 
                self.exchange.fetch_ticker(x).get('quoteVolume', 0), 
                reverse=True
            )[:MAX_SYMBOLS]
            
            logger.info(f"📊 Loaded {len(symbols)} symbols")
            return symbols
            
        except Exception as e:
            logger.error(f"Error loading symbols: {e}")
            return []

# ================= TECHNICAL ANALYSIS =================

def add_indicators(df):
    """Add technical indicators to dataframe"""
    if df.empty or len(df) < 50:
        return df
    
    df = df.copy()
    
    # Moving Averages
    df['ema_9'] = ta.trend.EMAIndicator(df['close'], window=9).ema_indicator()
    df['ema_21'] = ta.trend.EMAIndicator(df['close'], window=21).ema_indicator()
    df['ema_50'] = ta.trend.EMAIndicator(df['close'], window=50).ema_indicator()
    df['ema_200'] = ta.trend.EMAIndicator(df['close'], window=200).ema_indicator()
    
    # Momentum
    df['rsi'] = ta.momentum.RSIIndicator(df['close'], window=14).rsi()
    df['stoch_rsi'] = ta.momentum.StochRSIIndicator(df['close']).stochrsi()
    df['macd'] = ta.trend.MACD(df['close']).macd()
    df['macd_signal'] = ta.trend.MACD(df['close']).macd_signal()
    df['macd_diff'] = df['macd'] - df['macd_signal']
    
    # Volatility
    df['atr'] = ta.volatility.AverageTrueRange(
        df['high'], df['low'], df['close'], window=14
    ).average_true_range()
    
    # Bollinger Bands
    bb = ta.volatility.BollingerBands(df['close'], window=20, window_dev=2)
    df['bb_upper'] = bb.bollinger_hband()
    df['bb_lower'] = bb.bollinger_lband()
    df['bb_middle'] = bb.bollinger_mavg()
    
    # Volume
    df['volume_sma'] = df['volume'].rolling(window=20).mean()
    df['volume_ratio'] = df['volume'] / df['volume_sma'].replace(0, 1)
    
    # Support/Resistance
    df['resistance'] = df['high'].rolling(window=20).max()
    df['support'] = df['low'].rolling(window=20).min()
    
    return df

# ================= STRATEGIES =================

def check_strategies(df):
    """Run all strategy checks"""
    if df.empty or len(df) < 50:
        return {}
    
    latest = df.iloc[-1]
    results = {}
    
    # 1. Trend Following
    ema_bullish = (
        latest['close'] > latest['ema_9'] > latest['ema_21'] > 
        latest['ema_50'] > latest['ema_200']
    )
    ema_bearish = (
        latest['close'] < latest['ema_9'] < latest['ema_21'] < 
        latest['ema_50'] < latest['ema_200']
    )
    results['trend'] = 'BUY' if ema_bullish else 'SELL' if ema_bearish else 'NEUTRAL'
    
    # 2. RSI Overbought/Oversold
    if 'rsi' in latest:
        if latest['rsi'] < 30:
            results['rsi'] = 'BUY'
        elif latest['rsi'] > 70:
            results['rsi'] = 'SELL'
        else:
            results['rsi'] = 'NEUTRAL'
    
    # 3. MACD Crossover
    if 'macd' in latest and 'macd_signal' in latest:
        results['macd'] = 'BUY' if latest['macd'] > latest['macd_signal'] else 'SELL'
    
    # 4. Bollinger Bands
    if 'bb_lower' in latest and 'bb_upper' in latest:
        if latest['close'] < latest['bb_lower']:
            results['bollinger'] = 'BUY'
        elif latest['close'] > latest['bb_upper']:
            results['bollinger'] = 'SELL'
        else:
            results['bollinger'] = 'NEUTRAL'
    
    # 5. Support/Resistance
    if 'support' in latest and 'resistance' in latest:
        buffer = (latest['resistance'] - latest['support']) * 0.02
        if latest['close'] <= latest['support'] + buffer:
            results['sr'] = 'BUY'
        elif latest['close'] >= latest['resistance'] - buffer:
            results['sr'] = 'SELL'
        else:
            results['sr'] = 'NEUTRAL'
    
    # 6. Volume Spike
    if 'volume_ratio' in latest:
        if latest['volume_ratio'] > 1.5:
            if latest['close'] > latest['open']:
                results['volume'] = 'BUY'
            elif latest['close'] < latest['open']:
                results['volume'] = 'SELL'
        else:
            results['volume'] = 'NEUTRAL'
    
    # 7. Price Action
    if len(df) >= 3:
        prev1 = df.iloc[-2]
        prev2 = df.iloc[-3]
        
        # Bullish engulfing
        bullish = (
            prev1['close'] < prev1['open'] and
            latest['close'] > latest['open'] and
            latest['close'] > prev1['open'] and
            latest['open'] < prev1['close']
        )
        
        # Bearish engulfing
        bearish = (
            prev1['close'] > prev1['open'] and
            latest['close'] < latest['open'] and
            latest['close'] < prev1['open'] and
            latest['open'] > prev1['close']
        )
        
        results['price_action'] = 'BUY' if bullish else 'SELL' if bearish else 'NEUTRAL'
    
    return results

# ================= TELEGRAM =================

class TelegramBot:
    """Simple Telegram notification bot"""
    
    def __init__(self):
        self.bot = Bot(token=TELEGRAM_TOKEN)
        self.initialized = False
        self.init()
    
    def init(self):
        """Initialize Telegram bot"""
        try:
            # Test connection
            asyncio.run(self.bot.get_me())
            self.initialized = True
            logger.info("✅ Telegram bot initialized")
        except Exception as e:
            logger.error(f"Failed to initialize Telegram: {e}")
    
    async def send_async(self, message):
        """Send message asynchronously"""
        if not self.initialized:
            return
        
        for chat_id in CHAT_IDS:
            try:
                await self.bot.send_message(
                    chat_id=chat_id,
                    text=message,
                    parse_mode='HTML'
                )
                await asyncio.sleep(0.1)
            except Exception as e:
                logger.error(f"Telegram error: {e}")
    
    def send(self, message):
        """Send message synchronously"""
        asyncio.run(self.send_async(message))
    
    def format_signal(self, symbol, signal, entry, tp, sl, indicators, confidence):
        """Format signal message"""
        emoji = "🟢" if signal == "BUY" else "🔴"
        
        message = f"""
<b>{emoji} {symbol} - {signal} SIGNAL</b>

📊 <b>Entry:</b> ${entry:.4f}
🎯 <b>TP:</b> ${tp:.4f} (+{((tp-entry)/entry*100):.2f}%)
🛑 <b>SL:</b> ${sl:.4f} (-{((entry-sl)/entry*100):.2f}%)
📈 <b>Confidence:</b> {confidence}/7 indicators

<b>Confirmed by:</b>
"""
        
        for indicator in indicators:
            message += f"• {indicator}\n"
        
        message += f"\n<b>Risk:</b> {RISK_PERCENT}% per trade"
        return message
    
    def format_trade_update(self, symbol, side, entry, exit_price=None, pnl=0, reason=""):
        """Format trade update message"""
        if exit_price:
            emoji = "✅" if pnl > 0 else "❌"
            message = f"""
{emoji} <b>TRADE CLOSED - {symbol}</b>

💰 <b>Side:</b> {side}
📥 <b>Entry:</b> ${entry:.4f}
📤 <b>Exit:</b> ${exit_price:.4f}
📊 <b>P&L:</b> <code>{pnl:+.2f}%</code>
📝 <b>Reason:</b> {reason}
"""
        else:
            emoji = "📈" if side == "BUY" else "📉"
            message = f"""
{emoji} <b>TRADE OPENED - {symbol}</b>

💰 <b>Side:</b> {side}
📥 <b>Entry:</b> ${entry:.4f}
"""
        return message

# ================= AI INTEGRATION =================

async def get_ai_comment(symbol, signal):
    """Get AI comment for signal (optional)"""
    if not ENABLE_AI or not OPENAI_API_KEY:
        return ""
    
    try:
        import openai
        openai.api_key = OPENAI_API_KEY
        
        prompt = f"Provide a concise trading insight for {signal} signal on {symbol} in cryptocurrency trading."
        
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a trading expert providing brief, actionable insights."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=100,
            temperature=0.7
        )
        
        return response.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"AI error: {e}")
        return ""

# ================= TRADING BOT =================

class TradingBot:
    """Main trading bot"""
    
    def __init__(self):
        self.db = Database()
        self.exchange = ExchangeManager()
        self.telegram = TelegramBot()
        self.running = False
        
        # State
        self.symbols = []
        self.active_trades = {}
        self.signal_cooldown = {}
        self.daily_pnl = 0
        
        logger.info("🤖 Trading bot initialized!")
    
    async def scan_symbols(self):
        """Scan all symbols for signals"""
        if not self.symbols:
            self.symbols = self.exchange.get_tradeable_symbols()
        
        # Check max trades
        if len(self.active_trades) >= MAX_CONCURRENT_TRADES:
            logger.warning("Max concurrent trades reached")
            return
        
        for symbol in self.symbols:
            # Check cooldown
            if symbol in self.signal_cooldown:
                if datetime.now() < self.signal_cooldown[symbol]:
                    continue
            
            await self.analyze_symbol(symbol)
            await asyncio.sleep(0.5) # Rate limiting
    
    async def analyze_symbol(self, symbol):
        """Analyze a single symbol"""
        try:
            # Fetch data
            df = await self.exchange.fetch_ohlcv(symbol, PRIMARY_TIMEFRAME, 200)
            if df.empty:
                return
            
            # Add indicators
            df = add_indicators(df)
            if len(df) < 50:
                return
            
            # Run strategies
            results = check_strategies(df)
            if not results:
                return
            
            # Count signals
            buy_count = sum(1 for v in results.values() if v == 'BUY')
            sell_count = sum(1 for v in results.values() if v == 'SELL')
            
            # Check minimum confirmations
            if buy_count >= MIN_CONFIRMATIONS:
                signal = 'BUY'
                confirmed = [k for k, v in results.items() if v == 'BUY']
                confidence = buy_count
            elif sell_count >= MIN_CONFIRMATIONS:
                signal = 'SELL'
                confirmed = [k for k, v in results.items() if v == 'SELL']
                confidence = sell_count
            else:
                return
            
            # Calculate entry and exit
            latest = df.iloc[-1]
            entry = latest['close']
            atr = latest['atr'] or (latest['high'] - latest['low']) * 0.1
            
            if signal == 'BUY':
                sl = entry - (atr * STOP_LOSS_ATR)
                tp = entry + (atr * TAKE_PROFIT_ATR)
            else:
                sl = entry + (atr * STOP_LOSS_ATR)
                tp = entry - (atr * TAKE_PROFIT_ATR)
            
            # Save signal
            signal_id = self.db.save_signal(
                symbol, signal, entry, sl, tp, confirmed, 
                PRIMARY_TIMEFRAME, latest.get('rsi'), latest.get('volume')
            )
            
            # Send notification
            message = self.telegram.format_signal(
                symbol, signal, entry, tp, sl, confirmed, confidence
            )
            
            # Add AI comment if enabled
            if ENABLE_AI:
                ai_comment = await get_ai_comment(symbol, signal)
                if ai_comment:
                    message += f"\n\n💡 <b>AI Insight:</b>\n{ai_comment}"
            
            await self.telegram.send_async(message)
            
            # Execute trade
            await self.execute_trade(symbol, signal, entry, sl, tp, signal_id)
            
            # Set cooldown
            self.signal_cooldown[symbol] = datetime.now() + timedelta(minutes=COOLDOWN_MINUTES)
            
            logger.info(f"Signal: {symbol} {signal} at {entry:.4f}")
            
        except Exception as e:
            logger.error(f"Error analyzing {symbol}: {e}")
    
    async def execute_trade(self, symbol, signal, entry, sl, tp, signal_id):
        """Execute a trade (paper or real)"""
        try:
            # Save trade to database
            trade_id = self.db.save_trade(signal_id, symbol, signal, entry, sl, tp)
            
            # Paper trading - just log
            if PAPER_TRADING:
                logger.info(f"📝 PAPER TRADE: {signal} {symbol} at {entry:.4f}")
                trade_data = {
                    'id': trade_id,
                    'symbol': symbol,
                    'side': signal,
                    'entry_price': entry,
                    'stop_loss': sl,
                    'take_profit': tp,
                    'entry_time': datetime.now()
                }
                self.active_trades[symbol] = trade_data
                
                # Send trade opened notification
                message = self.telegram.format_trade_update(symbol, signal, entry)
                await self.telegram.send_async(message)
                
            else:
                # Real trading (optional - uncomment to enable)
                # position_size = self.calculate_position_size(symbol, sl, entry)
                # order = await asyncio.to_thread(
                # self.exchange.exchange.create_order,
                # symbol=symbol,
                # type='limit',
                # side=signal.lower(),
                # amount=position_size,
                # price=entry
                # )
                # logger.info(f"💰 REAL TRADE: {order}")
                pass
            
        except Exception as e:
            logger.error(f"Error executing trade: {e}")
    
    def calculate_position_size(self, symbol, sl_price, entry_price):
        """Calculate position size based on risk"""
        try:
            balance = 10000 # Default paper trading balance
            risk_amount = balance * (RISK_PERCENT / 100)
            risk_per_unit = abs(entry_price - sl_price)
            
            if risk_per_unit == 0:
                return 0
            
            position_size = risk_amount / risk_per_unit
            return round(position_size, 8) # Adjust precision as needed
            
        except Exception as e:
            logger.error(f"Error calculating position size: {e}")
            return 0
    
    async def monitor_trades(self):
        """Monitor active trades for exit conditions"""
        for symbol, trade in list(self.active_trades.items()):
            try:
                # Get current price
                ticker = await self.exchange.fetch_ticker(symbol)
                if not ticker:
                    continue
                
                current_price = ticker['last']
                entry = trade['entry_price']
                sl = trade['stop_loss']
                tp = trade['take_profit']
                side = trade['side']
                
                # Check exit conditions
                exit_reason = None
                exit_price = None
                
                if side == 'BUY':
                    if current_price >= tp:
                        exit_reason = 'TAKE_PROFIT'
                        exit_price = tp
                    elif current_price <= sl:
                        exit_reason = 'STOP_LOSS'
                        exit_price = sl
                else: # SELL
                    if current_price <= tp:
                        exit_reason = 'TAKE_PROFIT'
                        exit_price = tp
                    elif current_price >= sl:
                        exit_reason = 'STOP_LOSS'
                        exit_price = sl
                
                # Time-based exit (24 hours max)
                entry_time = trade['entry_time']
                if datetime.now() - entry_time > timedelta(hours=24):
                    exit_reason = 'TIMEOUT'
                    exit_price = current_price
                
                if exit_reason:
                    await self.close_trade(symbol, trade, exit_price, exit_reason)
                    
            except Exception as e:
                logger.error(f"Error monitoring {symbol}: {e}")
    
    async def close_trade(self, symbol, trade, exit_price, reason):
        """Close a trade"""
        try:
            entry = trade['entry_price']
            
            # Calculate P&L
            if trade['side'] == 'BUY':
                pnl = ((exit_price - entry) / entry) * 100
            else:
                pnl = ((entry - exit_price) / entry) * 100
            
            # Update database
            self.db.update_trade(trade['id'], exit_price, reason, pnl)
            
            # Update daily P&L
            self.daily_pnl += pnl
            
            # Remove from active trades
            del self.active_trades[symbol]
            
            # Send notification
            message = self.telegram.format_trade_update(
                symbol, trade['side'], entry, exit_price, pnl, reason
            )
            await self.telegram.send_async(message)
            
            logger.info(f"Trade closed: {symbol} {reason} P&L: {pnl:.2f}%")
            
        except Exception as e:
            logger.error(f"Error closing trade: {e}")
    
    async def daily_summary(self):
        """Send daily summary"""
        try:
            stats = self.db.get_daily_stats()
            
            message = f"""
📊 <b>DAILY TRADING SUMMARY</b>

📈 <b>Total Trades:</b> {stats['total']}
✅ <b>Winning Trades:</b> {stats['wins']}
❌ <b>Losing Trades:</b> {stats['losses']}
🎯 <b>Win Rate:</b> {stats['win_rate']:.1f}%
💰 <b>Average P&L:</b> {stats['avg_pnl']:.2f}%
📊 <b>Total P&L:</b> {stats['total_pnl']:.2f}%

<b>Active Trades:</b> {len(self.active_trades)}
<b>Daily P&L:</b> {self.daily_pnl:.2f}%
"""
            
            await self.telegram.send_async(message)
            
            # Reset daily P&L
            self.daily_pnl = 0
            
            logger.info("Daily summary sent")
            
        except Exception as e:
            logger.error(f"Error sending daily summary: {e}")
    
    async def run_cycle(self):
        """Run one scan cycle"""
        try:
            # Scan for signals
            await self.scan_symbols()
            
            # Monitor active trades
            await self.monitor_trades()
            
            # Check for daily summary
            now = datetime.now()
            if now.hour == DAILY_SUMMARY_HOUR and now.minute < 5:
                await self.daily_summary()
                await asyncio.sleep(300) # Avoid multiple summaries
            
            logger.debug(f"Cycle completed at {now}")
            
        except Exception as e:
            logger.error(f"Error in cycle: {e}")
    
    async def main_loop(self):
        """Main trading loop"""
        logger.info("🚀 Starting trading bot...")
        
        # Initial delay
        await asyncio.sleep(5)
        
        while self.running:
            try:
                start_time = time.time()
                
                await self.run_cycle()
                
                # Maintain scan interval
                elapsed = time.time() - start_time
                sleep_time = max(1, SCAN_INTERVAL - elapsed)
                
                await asyncio.sleep(sleep_time)
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                logger.error(f"Fatal error: {e}")
                await asyncio.sleep(60)
    
    def start(self):
        """Start the bot"""
        self.running = True
        
        # Signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
        
        # Run main loop
        try:
            asyncio.run(self.main_loop())
        except KeyboardInterrupt:
            self.stop()
    
    def stop(self):
        """Stop the bot gracefully"""
        logger.info("🛑 Stopping bot...")
        self.running = False
        
        # Close all trades
        asyncio.run(self.close_all_trades())
        
        logger.info("Bot stopped")
    
    async def close_all_trades(self):
        """Close all open trades"""
        for symbol, trade in list(self.active_trades.items()):
            ticker = await self.exchange.fetch_ticker(symbol)
            if ticker:
                await self.close_trade(symbol, trade, ticker['last'], 'BOT_STOPPED')
    
    def signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        logger.info(f"Received signal {signum}, shutting down...")
        self.stop()
        sys.exit(0)

# ================= MAIN =================

def main():
    """Main entry point"""
    # Print banner
    print(f"""
    {Fore.CYAN}╔══════════════════════════════════════════════════════════════╗
    ║ ║
    ║ 🤖 ENHANCED CRYPTO TRADING BOT 🤖 ║
    ║ ║
    ╚══════════════════════════════════════════════════════════════╝{Style.RESET_ALL}
    
    {Fore.GREEN}✅ Configuration loaded from .env file{Style.RESET_ALL}
    {Fore.YELLOW}📊 Paper Trading: {PAPER_TRADING}{Style.RESET_ALL}
    {Fore.YELLOW}🤖 AI Analysis: {ENABLE_AI}{Style.RESET_ALL}
    {Fore.YELLOW}⏱️ Scan Interval: {SCAN_INTERVAL}s{Style.RESET_ALL}
    {Fore.YELLOW}🎯 Min Confirmations: {MIN_CONFIRMATIONS}{Style.RESET_ALL}
    """)
    
    # Create bot and start
    bot = TradingBot()
    bot.start()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n{Fore.YELLOW}Bot stopped by user{Style.RESET_ALL}")
    except Exception as e:
        print(f"{Fore.RED}Fatal error: {e}{Style.RESET_ALL}")
        sys.exit(1)
