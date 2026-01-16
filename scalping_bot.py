import asyncio
import random
import time
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import numpy as np
from colorama import Fore, Back, Style, init

# تهيئة الألوان
init(autoreset=True)

# ==============================================================================
#                               إعدادات النظام (CONFIGURATION)
# ==============================================================================

@dataclass
class RiskConfig:
    max_concurrent_trades: int = 3
    stop_loss_percent: float = 1.5
    take_profit_percent: float = 2.5
    cooldown_seconds: int = 5  # فترة الراحة بين الصفقات
    trade_amount_usd: float = 100.0

@dataclass
class ScalpingConfig:
    symbol: str = "SOL/USDT"
    timeframe: str = "1m"

@dataclass
class AppConfig:
    risk_management: RiskConfig
    scalping: ScalpingConfig

# ==============================================================================
#                               هياكل البيانات (DATA STRUCTURES)
# ==============================================================================

class SignalType(Enum):
    BUY = "شراء"
    SELL = "بيع"
    HOLD = "انتظار"

@dataclass
class Trade:
    id: str
    symbol: str
    side: str
    entry_price: float
    entry_time: datetime
    quantity: float
    status: str
    exit_price: Optional[float] = None
    exit_time: Optional[datetime] = None
    profit_loss: Optional[float] = None
    profit_loss_percent: Optional[float] = None

@dataclass
class Signal:
    signal_type: SignalType
    price: float
    timestamp: datetime
    confidence: float
    reason: str
    indicators: Dict

# ==============================================================================
#                               محرك الاستراتيجية (STRATEGY ENGINE)
# ==============================================================================

class ScalpingStrategy:
    """محرك استراتيجية Scalping السريع"""
    
    def __init__(self, config: AppConfig):
        self.config = config
        self.trades: List[Trade] = []
        self.price_history: List[float] = []
        self.volume_history: List[float] = []
        self.timestamp_history: List[datetime] = []
        
        # إحصائيات الجلسة
        self.daily_profit = 0.0
        self.daily_loss = 0.0
        self.total_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0
        self.active_positions = 0
        
        self.last_signal_time = None

    def add_price_data(self, price: float, volume: float, timestamp: datetime):
        """إضافة بيانات السعر"""
        self.price_history.append(price)
        self.volume_history.append(volume)
        self.timestamp_history.append(timestamp)
        
        # الاحتفاظ بآخر 100 نقطة بيانات فقط لتقليل استهلاك الذاكرة
        if len(self.price_history) > 100:
            self.price_history.pop(0)
            self.volume_history.pop(0)
            self.timestamp_history.pop(0)
    
    def calculate_rsi(self, period: int = 14) -> float:
        if len(self.price_history) < period + 1:
            return 50.0
        prices = np.array(self.price_history)
        deltas = np.diff(prices)
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        
        # استخدام متوسط بسيط للأداء (يمكن استبداله بـ Wilder's Smoothing للدقة)
        avg_gain = np.mean(gains[-period:])
        avg_loss = np.mean(losses[-period:])
        
        if avg_loss == 0:
            return 100.0 if avg_gain > 0 else 50.0
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def calculate_bollinger_bands(self, period: int = 20) -> Tuple[float, float, float]:
        if len(self.price_history) < period:
            current = self.price_history[-1] if self.price_history else 0
            return current, current, current
        
        prices = np.array(self.price_history[-period:])
        sma = np.mean(prices)
        std = np.std(prices)
        
        upper = sma + (std * 2)
        lower = sma - (std * 2)
        return float(upper), float(sma), float(lower)

    def calculate_momentum(self) -> float:
        if len(self.price_history) < 10: return 0.0
        start = self.price_history[-10]
        end = self.price_history[-1]
        return ((end - start) / start) * 100

    def generate_signal(self, current_price: float) -> Signal:
        """توليد الإشارة بناءً على المؤشرات"""
        
        if len(self.price_history) < 20:
            return Signal(SignalType.HOLD, current_price, datetime.now(), 0, "Gathering Data...", {})

        # التحقق من فترة الراحة (Cooldown)
        if self.last_signal_time:
            elapsed = (datetime.now() - self.last_signal_time).total_seconds()
            if elapsed < self.config.risk_management.cooldown_seconds:
                return Signal(SignalType.HOLD, current_price, datetime.now(), 0, "Cooldown", {})

        # حساب المؤشرات
        rsi = self.calculate_rsi()
        upper_bb, mid_bb, lower_bb = self.calculate_bollinger_bands()
        momentum = self.calculate_momentum()
        
        indicators = {
            "rsi": rsi,
            "upper_bb": upper_bb,
            "lower_bb": lower_bb,
            "momentum": momentum
        }

        # --- منطق الاستراتيجية (Strategy Logic) ---
        
        # 1. إشارة شراء (Oversold + Bounce)
        # السعر تحت الباند السفلي + RSI منخفض وبدأ بالارتفاع
        if current_price <= lower_bb and rsi < 35:
            confidence = (35 - rsi) * 2 + 50 # حساب نسبة الثقة
            if self.active_positions < self.config.risk_management.max_concurrent_trades:
                return Signal(SignalType.BUY, current_price, datetime.now(), confidence, 
                              f"Oversold (RSI: {rsi:.1f}) + BB Breakout", indicators)

        # 2. إشارة بيع (Overbought + Resistance)
        # السعر فوق الباند العلوي + RSI مرتفع
        elif current_price >= upper_bb and rsi > 65:
            confidence = (rsi - 65) * 2 + 50
            return Signal(SignalType.SELL, current_price, datetime.now(), confidence, 
                          f"Overbought (RSI: {rsi:.1f}) + BB Resistance", indicators)

        # 3. إغلاق الصفقات (Take Profit / Stop Loss)
        # هذا الجزء يتم التعامل معه في إدارة الصفقات، لكن يمكن إرسال إشارة هنا أيضاً
        
        return Signal(SignalType.HOLD, current_price, datetime.now(), 0, "No clear trend", indicators)

    def execute_trade(self, signal: Signal) -> Optional[Trade]:
        if signal.signal_type == SignalType.HOLD: return None
        
        # حساب الكمية
        qty = self.config.risk_management.trade_amount_usd / signal.price
        trade_id = f"TRD-{int(time.time())}"
        
        trade = Trade(
            id=trade_id,
            symbol=self.config.scalping.symbol,
            side=signal.signal_type.value,
            entry_price=signal.price,
            entry_time=signal.timestamp,
            quantity=qty,
            status="OPEN"
        )
        
        self.trades.append(trade)
        self.active_positions += 1
        self.total_trades += 1
        self.last_signal_time = datetime.now()
        
        return trade

    def update_positions(self, current_price: float) -> List[Trade]:
        """فحص الصفقات المفتوحة للربح أو الخسارة"""
        closed_trades = []
        
        for trade in self.trades:
            if trade.status != "OPEN": continue
            
            # حساب الربح/الخسارة الحالية
            if trade.side == "شراء":
                pnl_percent = ((current_price - trade.entry_price) / trade.entry_price) * 100
            else: # بيع (Short) - افتراضي
                pnl_percent = ((trade.entry_price - current_price) / trade.entry_price) * 100
            
            # التحقق من أهداف الربح والخسارة
            is_tp = pnl_percent >= self.config.risk_management.take_profit_percent
            is_sl = pnl_percent <= -self.config.risk_management.stop_loss_percent
            
            if is_tp or is_sl:
                trade.status = "CLOSED"
                trade.exit_price = current_price
                trade.exit_time = datetime.now()
                trade.profit_loss_percent = pnl_percent
                trade.profit_loss = (pnl_percent / 100) * self.config.risk_management.trade_amount_usd
                
                if trade.profit_loss > 0:
                    self.daily_profit += trade.profit_loss
                    self.winning_trades += 1
                else:
                    self.daily_loss += abs(trade.profit_loss)
                    self.losing_trades += 1
                
                self.active_positions -= 1
                closed_trades.append(trade)
        
        return closed_trades

# ==============================================================================
#                               محاكي السوق (MARKET SIMULATOR)
# ==============================================================================

class MarketSimulator:
    """يولد بيانات سوق وهمية للاختبار"""
    def __init__(self, start_price=145.00):
        self.current_price = start_price
        self.trend = 0 # 0: Neutral, 1: Bullish, -1: Bearish
        self.steps = 0

    def tick(self) -> Tuple[float, float]:
        """إرجاع (السعر، الحجم)"""
        self.steps += 1
        
        # تغيير الاتجاه كل فترة بشكل عشوائي
        if self.steps % 50 == 0:
            self.trend = random.choice([-1, 0, 1])
        
        # حركة عشوائية (Random Walk) + تأثير الاتجاه
        volatility = self.current_price * 0.0005 # 0.05% تقلب
        change = random.gauss(0, volatility)
        
        if self.trend == 1: change += (volatility * 0.2)
        elif self.trend == -1: change -= (volatility * 0.2)
        
        self.current_price += change
        
        # حجم وهمي
        volume = random.uniform(1000, 50000)
        
        return self.current_price, volume

# ==============================================================================
#                               المشغل الرئيسي (MAIN APP)
# ==============================================================================

async def main():
    # 1. الإعدادات
    risk_cfg = RiskConfig(
        take_profit_percent=0.8, # Scalping هدف صغير
        stop_loss_percent=0.4,   # وقف خسارة ضيق
        trade_amount_usd=1000.0
    )
    scalp_cfg = ScalpingConfig(symbol="SOL/USDT")
    config = AppConfig(risk_cfg, scalp_cfg)
    
    # 2. تشغيل المحرك
    bot = ScalpingStrategy(config)
    market = MarketSimulator(start_price=150.00)
    
    print(f"{Fore.CYAN}{Style.BRIGHT}==========================================")
    print(f"{Fore.CYAN}{Style.BRIGHT}   🚀 SCALPING BOT PRO - ENGINE STARTED   ")
    print(f"{Fore.CYAN}{Style.BRIGHT}   Symbol: {scalp_cfg.symbol} | Mode: Simulation ")
    print(f"{Fore.CYAN}{Style.BRIGHT}==========================================\n")

    try:
        while True:
            # A. جلب البيانات (محاكاة)
            price, volume = market.tick()
            timestamp = datetime.now()
            
            # B. تغذية البوت بالبيانات
            bot.add_price_data(price, volume, timestamp)
            
            # C. تحليل وتوليد الإشارة
            signal = bot.generate_signal(price)
            
            # D. إدارة الصفقات المفتوحة
            closed_trades = bot.update_positions(price)
            
            # طباعة الصفقات المغلقة
            for t in closed_trades:
                color = Fore.GREEN if t.profit_loss > 0 else Fore.RED
                icon = "💰 WIN" if t.profit_loss > 0 else "🔻 LOSS"
                print(f"{color}{icon} Trade Closed | PnL: ${t.profit_loss:.2f} ({t.profit_loss_percent:.2f}%)")

            # E. تنفيذ صفقات جديدة
            if signal.signal_type != SignalType.HOLD:
                trade = bot.execute_trade(signal)
                if trade:
                    color = Fore.GREEN if signal.signal_type == SignalType.BUY else Fore.MAGENTA
                    print(f"\n{Back.WHITE}{Fore.BLACK} 🔔 SIGNAL {Style.RESET_ALL} {color}{signal.signal_type.value} @ ${price:.2f}")
                    print(f"   Reason: {signal.reason} | Conf: {signal.confidence:.0f}%")
                    print(f"   RSI: {signal.indicators['rsi']:.1f} | BB-Low: {signal.indicators['lower_bb']:.2f}\n")

            # طباعة لوحة القيادة (Live Dashboard) - تحديث كل 10 خطوات لعدم إغراق الشاشة
            if market.steps % 10 == 0:
                rsi_val = bot.calculate_rsi()
                trend_icon = "📈" if rsi_val > 50 else "📉"
                pnl_color = Fore.GREEN if (bot.daily_profit - bot.daily_loss) >= 0 else Fore.RED
                
                status_line = (
                    f"{Fore.YELLOW}Price: ${price:.3f} {trend_icon} | "
                    f"RSI: {rsi_val:.1f} | "
                    f"Active: {bot.active_positions} | "
                    f"Net PnL: {pnl_color}${bot.daily_profit - bot.daily_loss:.2f}"
                )
                print(f"\r{status_line}", end="", flush=True)

            # سرعة المحاكاة (سريع جداً لغرض العرض)
            # في الحقيقة، هذا الـ sleep يكون بناءً على الـ Tick القادم من الـ WebSocket
            await asyncio.sleep(0.05)

    except KeyboardInterrupt:
        print(f"\n\n{Fore.YELLOW}🛑 Bot Stopped.")
        print(f"{Fore.CYAN}--- Final Report ---")
        print(f"Total Trades: {bot.total_trades}")
        print(f"Wins: {bot.winning_trades} | Losses: {bot.losing_trades}")
        net = bot.daily_profit - bot.daily_loss
        print(f"Net Profit: {Fore.GREEN if net > 0 else Fore.RED}${net:.2f}")

if __name__ == "__main__":
    try:
        # Check for numpy installation
        import numpy
        asyncio.run(main())
    except ImportError:
        print("Please install numpy first: pip install numpy")