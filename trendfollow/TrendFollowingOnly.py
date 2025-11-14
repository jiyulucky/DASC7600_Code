import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
from sklearn.model_selection import ParameterGrid

# Environment setup
warnings.filterwarnings('ignore')
sns.set_style("whitegrid")
sns.set_palette("deep")
plt.rcParams['figure.figsize'] = (14, 7)

# Position management strategy enumeration
POSITION_METHOD_FIXED = 'fixed'  # Fixed proportion
POSITION_METHOD_RESIDUAL = 'residual'  # Residual capital proportion
POSITION_METHOD_VOLATILITY = 'volatility'  # Based on volatility
POSITION_METHOD_SIGNAL_STRENGTH = 'signal_strength'  # Based on signal strength


# ==================== Data Loading Module ====================
class TreasuryDataLoader:
    def __init__(self):
        self.treasury_symbols = {
            'SHY': '1-3 Year Treasury',
            'IEI': '3-7 Year Treasury',
            'IEF': '7-10 Year Treasury',
            'TLT': '20+ Year Treasury',
            'BIL': 'Short-term Treasury (Overnight Repo Proxy)'
        }

    def load_data(self, symbols, start_date='2000-01-01', end_date=None):
        """Load multi-asset Treasury data"""
        if not end_date:
            end = datetime.today().strftime('%Y-%m-%d')

        data = {}
        for symbol in symbols:
            try:
                ticker = yf.Ticker(symbol)
                df = ticker.history(start=start_date, end=end_date)

                if not df.empty:
                    data[symbol] = df['Close'].rename('price')
                    print(f"Successfully loaded {symbol} data: {df.index.min()} to {df.index.max()}")
                else:
                    print(f"Warning: {symbol} data is empty")
            except Exception as e:
                print(f"Failed to load {symbol} data: {e}")

        if data:
            return pd.DataFrame(data).dropna()
        else:
            print("Error: All asset data loading failed")
            return pd.DataFrame()

    def fetch_yield_curve_data(self, start_date='2000-01-01', end_date=None):
        """Fetch yield curve data"""
        if not end_date:
            end_date = datetime.today().strftime('%Y-%m-%d')

        try:
            tlt = self.load_data(['TLT'], start_date, end_date)['TLT'].rename('long_term')
            ief = self.load_data(['IEF'], start_date, end_date)['IEF'].rename('medium_term')
            shy = self.load_data(['SHY'], start_date, end_date)['SHY'].rename('short_term')

            df = pd.concat([tlt, ief, shy], axis=1).dropna()

            if not df.empty:
                df['10y-2y'] = df['long_term'] - df['short_term']
                df['10y-5y'] = df['long_term'] - df['medium_term']
                print(f"Yield curve data range: {df.index.min()} to {df.index.max()}")
                return df
            else:
                print("Error: Yield curve data is empty")
                return pd.DataFrame()

        except Exception as e:
            print(f"Failed to fetch yield curve data: {e}")
            return pd.DataFrame()


# ==================== Basic Trend Strategy ====================
class BaseTrendStrategy:
    """Basic Dual Moving Average Trend Following Strategy"""

    def __init__(self, short_window=50, long_window=200, asset='TLT',
                 position_size=1.0, position_method=POSITION_METHOD_FIXED):
        """
        short_window: Short-term moving average window
        long_window: Long-term moving average window
        asset: Target asset
        position_size: Position size (proportion)
        position_method: Position management method
        """
        self.short_window = short_window
        self.long_window = long_window
        self.asset = asset
        self.position_size = position_size
        self.position_method = position_method
        self.transaction_cost = 0.0005

    def calculate_signals(self, data):
        """Calculate trading signals"""
        if self.asset not in data.columns:
            print(f"Error: {self.asset} column missing in data")
            return pd.DataFrame()

        df = data[[self.asset]].copy()
        df.columns = ['price']

        # Calculate moving averages
        df['short_ma'] = df['price'].rolling(self.short_window).mean()
        df['long_ma'] = df['price'].rolling(self.long_window).mean()

        # Generate signals
        df['signal'] = np.where(df['short_ma'] > df['long_ma'], 1, -1)

        # Calculate signal strength (percentage distance between MAs)
        df['signal_strength'] = (df['short_ma'] - df['long_ma']) / df['long_ma']

        # Calculate returns
        df['return'] = df['price'].pct_change()

        # Calculate volatility
        df['volatility'] = df['return'].rolling(30).std()

        return df

    def apply_position_management(self, df):
        """Apply position management strategy"""
        if self.position_method == POSITION_METHOD_FIXED:
            # Fixed proportion position
            df['position'] = df['signal'] * self.position_size

        elif self.position_method == POSITION_METHOD_RESIDUAL:
            # Residual capital proportion position
            # Initial position
            df['position'] = df['signal'] * self.position_size

            # Calculate cumulative returns
            df['cumulative_return'] = (1 + df['return']).cumprod()

            # Dynamically adjust position size
            # Assume initial capital is 1, then residual capital proportion is the reciprocal of cumulative returns
            # But more commonly, use the proportion of residual capital
            # Simplified handling: each time use a fixed proportion of residual capital
            for i in range(1, len(df)):
                prev_cum = df['cumulative_return'].iloc[i - 1]
                df['position'].iloc[i] = df['signal'].iloc[i] * self.position_size * prev_cum

        elif self.position_method == POSITION_METHOD_VOLATILITY:
            # Adjust position based on volatility
            # Higher volatility, smaller position
            # Use inverse of 30-day volatility
            avg_vol = df['volatility'].mean()
            if avg_vol > 0:
                # Normalized volatility adjustment factor
                vol_factor = avg_vol / df['volatility']
                vol_factor = vol_factor.clip(0.5, 2.0)  # Limit adjustment range
                df['position'] = df['signal'] * self.position_size * vol_factor
            else:
                df['position'] = df['signal'] * self.position_size

        elif self.position_method == POSITION_METHOD_SIGNAL_STRENGTH:
            # Adjust position based on signal strength
            # Stronger signal, larger position
            max_strength = df['signal_strength'].abs().max()
            if max_strength > 0:
                strength_factor = df['signal_strength'].abs() / max_strength
                df['position'] = df['signal'] * self.position_size * strength_factor
            else:
                df['position'] = df['signal'] * self.position_size

        else:
            df['position'] = df['signal'] * self.position_size

        # Ensure position is between -1 and 1
        df['position'] = df['position'].clip(-1.0, 1.0)

        return df

    def backtest(self, data):
        """Execute backtest"""
        df = self.calculate_signals(data)

        if df.empty:
            print("Error: Cannot calculate signals, returning empty DataFrame")
            return pd.DataFrame()

        df = self.apply_position_management(df)

        # Calculate strategy returns
        df['strategy_return'] = df['position'].shift(1) * df['return']

        # Calculate transaction costs
        position_changes = df['position'].diff().abs()
        df.loc[position_changes > 0, 'strategy_return'] -= self.transaction_cost

        # Calculate cumulative returns
        df['cumulative_strategy'] = (1 + df['strategy_return']).cumprod()
        df['cumulative_buy_hold'] = (1 + df['return']).cumprod()

        return df

    def plot_results(self, df):
        """Visualize results"""
        if df.empty:
            print("Error: Cannot plot, data is empty")
            return None

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

        # Price and moving averages chart
        ax1.plot(df['price'], label='Price', alpha=0.7)
        ax1.plot(df['short_ma'], label=f'{self.short_window}-day MA')
        ax1.plot(df['long_ma'], label=f'{self.long_window}-day MA')
        ax1.set_title(f'{self.asset} Price and Moving Averages')
        ax1.legend()

        # Position chart
        ax2.plot(df.index, df['position'], label='Position', drawstyle='steps-post')
        ax2.set_ylim(-1.5, 1.5)
        ax2.set_title('Position')
        ax2.legend()

        # Returns comparison chart
        ax3.plot(df['cumulative_strategy'], label='Strategy')
        ax3.plot(df['cumulative_buy_hold'], label='Buy & Hold')
        ax3.set_title('Cumulative Returns')
        ax3.legend()

        plt.tight_layout()
        plt.show()

        return fig


# ==================== Advanced Trend Strategy ====================
class AdvancedTrendStrategy(BaseTrendStrategy):
    """Advanced Trend Strategy: Incorporating volatility adjustment and stop-loss mechanism"""

    def __init__(self, short_window=50, long_window=200, asset='TLT',
                 vol_lookback=60, stop_loss=0.1, position_size=1.0,
                 position_method=POSITION_METHOD_FIXED):
        """
        vol_lookback: Volatility calculation window
        stop_loss: Stop-loss ratio
        position_size: Position size
        position_method: Position management method
        """
        super().__init__(short_window, long_window, asset, position_size, position_method)
        self.vol_lookback = vol_lookback
        self.stop_loss = stop_loss

    def calculate_signals(self, data):
        """Calculate trading signals (with volatility adjustment and stop-loss)"""
        df = super().calculate_signals(data)

        if df.empty:
            return pd.DataFrame()

        # Calculate volatility
        df['daily_vol'] = df['return'].rolling(self.vol_lookback).std()

        # Apply stop-loss mechanism
        if self.stop_loss:
            df['cumulative_max'] = df['price'].cummax()
            df['drawdown'] = (df['cumulative_max'] - df['price']) / df['cumulative_max']
            df['signal'] = np.where(df['drawdown'] > self.stop_loss, 0, df['signal'])

        return df


# ==================== Multi-Timeframe Strategy ====================
class MultiTimeframeStrategy(AdvancedTrendStrategy):
    """Multi-timeframe Trend Strategy"""

    def __init__(self, short_window=50, long_window=200, asset='TLT',
                 weekly_window=20, monthly_window=6, **kwargs):
        super().__init__(short_window, long_window, asset, **kwargs)
        self.weekly_window = weekly_window
        self.monthly_window = monthly_window

    def calculate_signals(self, data):
        df = super().calculate_signals(data)

        if df.empty:
            return pd.DataFrame()

        # Calculate weekly signals
        weekly_df = data[[self.asset]].resample('W').last()
        weekly_df['weekly_ma'] = weekly_df[self.asset].rolling(self.weekly_window).mean()
        weekly_signal = np.where(weekly_df['weekly_ma'] > weekly_df[self.asset].shift(1), 1, -1)
        weekly_signal = pd.Series(weekly_signal, index=weekly_df.index)

        # Calculate monthly signals
        monthly_df = data[[self.asset]].resample('M').last()
        monthly_df['monthly_ma'] = monthly_df[self.asset].rolling(self.monthly_window).mean()
        monthly_signal = np.where(monthly_df['monthly_ma'] > monthly_df[self.asset].shift(1), 1, -1)
        monthly_signal = pd.Series(monthly_signal, index=monthly_df.index)

        # Align signals to daily frequency
        df['weekly_signal'] = weekly_signal.reindex(df.index, method='ffill')
        df['monthly_signal'] = monthly_signal.reindex(df.index, method='ffill')

        # Composite signal (Daily + Weekly + Monthly)
        df['composite_signal'] = (df['signal'] + df['weekly_signal'] + df['monthly_signal']) / 3
        df['signal'] = np.where(df['composite_signal'] > 0, 1, -1)

        # Calculate new signal strength
        df['signal_strength'] = df['composite_signal']

        return df


# ==================== Parameter Optimization Module ====================
class ParameterOptimizer:
    """Strategy Parameter Optimizer"""

    def __init__(self, strategy_class, param_grid, asset='TLT'):
        """
        strategy_class: Strategy class
        param_grid: Parameter grid
        asset: Asset name
        """
        self.strategy_class = strategy_class
        self.param_grid = param_grid
        self.asset = asset

    @staticmethod
    def calculate_performance_metrics(returns):
        """Calculate strategy performance metrics"""
        if returns.empty:
            return {
                'cumulative_return': 0,
                'annualized_return': 0,
                'volatility': 0,
                'sharpe_ratio': 0,
                'max_drawdown': 0
            }

        cumulative_return = (1 + returns).prod() - 1
        annualized_return = (1 + cumulative_return) ** (252 / len(returns)) - 1
        volatility = returns.std() * np.sqrt(252)
        sharpe_ratio = annualized_return / volatility if volatility > 0 else 0

        cumulative_returns = (1 + returns).cumprod()
        cumulative_max = cumulative_returns.cummax()
        drawdown = (cumulative_returns - cumulative_max) / cumulative_max
        max_drawdown = drawdown.min()

        return {
            'cumulative_return': cumulative_return,
            'annualized_return': annualized_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown
        }

    def optimize(self, data, metric='sharpe_ratio'):
        """Execute parameter optimization"""
        results = []
        best_metric = -np.inf
        best_params = None
        best_metrics = None  # Store performance metrics for best parameters

        for params in ParameterGrid(self.param_grid):
            try:
                strategy = self.strategy_class(asset=self.asset, **params)
                df = strategy.backtest(data)

                if df.empty or df['strategy_return'].dropna().empty:
                    continue

                metrics = self.calculate_performance_metrics(df['strategy_return'].dropna())

                result = {
                    'params': params,
                    'metrics': metrics
                }
                results.append(result)

                if metrics.get(metric, -np.inf) > best_metric:
                    best_metric = metrics[metric]
                    best_params = params
                    best_metrics = metrics  # Save best performance metrics
            except Exception as e:
                print(f"Parameter optimization error: {e}")

        if not results:
            print("Warning: No valid parameter combinations")
            return pd.DataFrame(), None, None

        results_df = pd.DataFrame([{
            **r['params'],
            **r['metrics']
        } for r in results])

        return results_df, best_params, best_metrics  # Return best parameters and corresponding metrics



# ==================== Portfolio Strategy ====================
class TreasuryPortfolio:
    """Treasury Portfolio Strategy"""

    def __init__(self, assets, strategy_params, strategy_class=AdvancedTrendStrategy):
        self.assets = assets
        self.strategy_params = strategy_params
        self.strategy_class = strategy_class

    def run(self, data):
        portfolio_returns = pd.Series(0.0, index=data.index, name='portfolio_return')
        valid_assets = 0

        for asset in self.assets:
            if asset not in data.columns:
                print(f"Warning: Asset {asset} not in data, skipping")
                continue

            asset_params = self.strategy_params.get(asset, {})

            valid_params = {}
            if 'short_window' in asset_params:
                valid_params['short_window'] = asset_params['short_window']
            if 'long_window' in asset_params:
                valid_params['long_window'] = asset_params['long_window']
            if 'vol_lookback' in asset_params and hasattr(self.strategy_class, 'vol_lookback'):
                valid_params['vol_lookback'] = asset_params['vol_lookback']
            if 'stop_loss' in asset_params and hasattr(self.strategy_class, 'stop_loss'):
                valid_params['stop_loss'] = asset_params['stop_loss']
            if 'position_size' in asset_params:
                valid_params['position_size'] = asset_params['position_size']
            if 'position_method' in asset_params:
                valid_params['position_method'] = asset_params['position_method']

            strategy = self.strategy_class(asset=asset, **valid_params)

            df = strategy.backtest(data)
            if not df.empty and 'strategy_return' in df.columns:
                portfolio_returns = portfolio_returns.add(df['strategy_return'], fill_value=0)
                valid_assets += 1

        if valid_assets == 0:
            print("Error: No valid asset strategies")
            return pd.Series(dtype=float), pd.Series(dtype=float)

        portfolio_returns /= valid_assets
        cumulative_portfolio = (1 + portfolio_returns).cumprod()

        return portfolio_returns, cumulative_portfolio


# ==================== Market Regime Detection ====================
class MarketRegimeDetector:
    """Market Regime Detector"""

    def __init__(self, yield_curve_data):
        self.yield_curve_data = yield_curve_data

    def detect_regimes(self):
        if self.yield_curve_data is None or self.yield_curve_data.empty:
            print("Error: Yield curve data is empty")
            return pd.DataFrame()

        df = self.yield_curve_data.copy()

        if '10y-2y' in df.columns:
            slope_col = '10y-2y'
        elif '10y-5y' in df.columns:
            slope_col = '10y-5y'
        else:
            print("Error: No available spread data")
            return pd.DataFrame()

        df['slope'] = df[slope_col]

        conditions = [
            df['slope'] > 0.5,
            df['slope'] < -0.5,
            (df['slope'] >= -0.5) & (df['slope'] <= 0.5)
        ]
        choices = ['steepening', 'inverting', 'neutral']

        df['regime'] = np.select(conditions, choices, default='neutral')

        if 'long_term' in df.columns:
            df['volatility'] = df['long_term'].pct_change().rolling(30).std()
            df['vol_regime'] = np.where(df['volatility'] > df['volatility'].quantile(0.75), 'high', 'low')
        else:
            df['vol_regime'] = 'unknown'

        return df


def generate_strategy_description(strategy_name, params, metrics):
    """Generate strategy description text"""
    description = f"Strategy Name: {strategy_name}\n"

    # Parameter description
    description += "\nParameter Configuration:\n"
    for key, value in params.items():
        description += f"  - {key}: {value}\n"

    # Performance metrics description
    description += "\nPerformance Metrics:\n"
    for key, value in metrics.items():
        if key == 'max_drawdown':
            value = f"{value * 100:.2f}%"  # Convert to percentage format
        elif key == 'sharpe_ratio':
            value = f"{value:.2f}"  # Keep two decimal places
        elif key in ['cumulative_return', 'annualized_return']:
            value = f"{value * 100:.2f}%"  # Convert to percentage format
        description += f"  - {key}: {value}\n"

    return description


# ==================== Main Execution Flow ====================
def main():
    # 1. Load data
    print("=" * 50)
    print("Loading US Treasury Market Data")
    print("=" * 50)

    data_loader = TreasuryDataLoader()
    assets = ['SHY', 'IEI', 'IEF', 'TLT']
    data = data_loader.load_data(assets, start_date='2005-01-01')

    if data.empty:
        print("Error: Data loading failed, cannot continue execution")
        return

    yield_curve_data = data_loader.fetch_yield_curve_data(start_date='2005-01-01')

    # Test different position management methods
    position_methods = [
        POSITION_METHOD_FIXED,
        POSITION_METHOD_RESIDUAL,
        POSITION_METHOD_VOLATILITY,
        POSITION_METHOD_SIGNAL_STRENGTH
    ]

    position_size = 0.3  # 30% position

    strategy_results = {}

    for method in position_methods:
        print("\n" + "=" * 50)
        print(f"Testing Position Management Method: {method}")
        print("=" * 50)

        strategy = BaseTrendStrategy(
            short_window=50,
            long_window=200,
            asset='TLT',
            position_size=position_size,
            position_method=method
        )

        results = strategy.backtest(data)

        if not results.empty:
            strategy.plot_results(results)
            metrics = ParameterOptimizer.calculate_performance_metrics(results['strategy_return'].dropna())
            print(f"{method} Method Performance:")
            print(pd.Series(metrics))
            strategy_results[method] = results
        else:
            print(f"{method} method backtest failed")

    # 2. Basic Trend Strategy (using fixed position as benchmark)
    print("\n" + "=" * 50)
    print("Running Basic Dual Moving Average Trend Strategy (TLT)")
    print("=" * 50)

    base_strategy = BaseTrendStrategy(
        short_window=50,
        long_window=200,
        asset='TLT',
        position_size=1.0,  # Full position
        position_method=POSITION_METHOD_FIXED
    )
    base_results = base_strategy.backtest(data)

    if not base_results.empty:
        base_fig = base_strategy.plot_results(base_results)
        base_metrics = ParameterOptimizer.calculate_performance_metrics(base_results['strategy_return'].dropna())
        print("Base Strategy Performance:")
        print(pd.Series(base_metrics))
    else:
        print("Base strategy backtest failed")

    # 3. Advanced Trend Strategy (volatility adjustment + stop-loss)
    print("\n" + "=" * 50)
    print("Running Advanced Trend Strategy (TLT)")
    print("=" * 50)

    advanced_strategy = AdvancedTrendStrategy(
        short_window=50,
        long_window=200,
        asset='TLT',
        vol_lookback=60,
        stop_loss=0.1,
        position_size=0.5,  # 50% position
        position_method=POSITION_METHOD_VOLATILITY  # Use volatility-based position management
    )
    advanced_results = advanced_strategy.backtest(data)

    if not advanced_results.empty:
        advanced_fig = advanced_strategy.plot_results(advanced_results)
        advanced_metrics = ParameterOptimizer.calculate_performance_metrics(
            advanced_results['strategy_return'].dropna())
        print("Advanced Strategy Performance:")
        print(pd.Series(advanced_metrics))
    else:
        print("Advanced strategy backtest failed")

    # 4. Multi-Timeframe Strategy
    print("\n" + "=" * 50)
    print("Running Multi-Timeframe Trend Strategy (TLT)")
    print("=" * 50)

    multi_tf_strategy = MultiTimeframeStrategy(
        short_window=50,
        long_window=200,
        asset='TLT',
        weekly_window=20,
        monthly_window=6,
        vol_lookback=60,
        stop_loss=0.1,
        position_size=0.4,  # 40% position
        position_method=POSITION_METHOD_SIGNAL_STRENGTH  # Based on signal strength
    )
    multi_tf_results = multi_tf_strategy.backtest(data)

    if not multi_tf_results.empty:
        multi_tf_fig = multi_tf_strategy.plot_results(multi_tf_results)
        multi_tf_metrics = ParameterOptimizer.calculate_performance_metrics(
            multi_tf_results['strategy_return'].dropna())
        print("Multi-Timeframe Strategy Performance:")
        print(pd.Series(multi_tf_metrics))
    else:
        print("Multi-timeframe strategy backtest failed")

    # Store optimal parameters for each strategy
    optimal_strategies = {}

    # 5. Parameter Optimization
    print("\n" + "=" * 50)
    print("Executing Parameter Optimization (TLT)")
    print("=" * 50)

    param_grid = {
        'short_window': [20, 50, 100],
        'long_window': [100, 200, 300],
        'stop_loss': [None, 0.05, 0.1, 0.15],
        'position_size': [0.2, 0.3, 0.5],  # Test different position sizes
        'position_method': [
            POSITION_METHOD_FIXED,
            POSITION_METHOD_VOLATILITY,
            POSITION_METHOD_SIGNAL_STRENGTH
        ]
    }

    optimizer = ParameterOptimizer(AdvancedTrendStrategy, param_grid, asset='TLT')
    results_df, best_params, best_metrics = optimizer.optimize(data, metric='sharpe_ratio')  # Receive performance metrics

    if results_df.empty or best_params is None:
        print("Parameter optimization failed, using default parameters")
        best_params = {
            'short_window': 50,
            'long_window': 200,
            'stop_loss': 0.1,
            'position_size': 0.3,
            'position_method': POSITION_METHOD_VOLATILITY
        }
        # Calculate default parameter performance
        default_strategy = AdvancedTrendStrategy(asset='TLT', **best_params)
        df = default_strategy.backtest(data)
        best_metrics = ParameterOptimizer.calculate_performance_metrics(df['strategy_return'].dropna())
    else:
        print("Best Parameter Combination:")
        print(best_params)
        print("Corresponding Performance Metrics:")
        print(pd.Series(best_metrics))

        # Store TLT optimal strategy
        optimal_strategies['TLT_Advanced'] = {
            'params': best_params,
            'metrics': best_metrics,
            'strategy_class': 'AdvancedTrendStrategy'
        }

        # Visualize parameter optimization results
        plt.figure(figsize=(14, 8))
        pivot_table = results_df.pivot_table(index='position_size', columns='position_method', values='sharpe_ratio',
                                             aggfunc='mean')
        sns.heatmap(pivot_table, annot=True, cmap='coolwarm')
        plt.title('Sharpe Ratio Heatmap for Different Position Management Methods')
        plt.show()


    # 6. Run strategy with optimized parameters
    print("\n" + "=" * 50)
    print("Running Strategy with Optimized Parameters (TLT)")
    print("=" * 50)

    optimized_strategy = AdvancedTrendStrategy(asset='TLT', **best_params)
    optimized_results = optimized_strategy.backtest(data)

    if not optimized_results.empty:
        optimized_fig = optimized_strategy.plot_results(optimized_results)
    else:
        print("Optimized strategy backtest failed")

    # 7. Portfolio Strategy
    print("\n" + "=" * 50)
    print("Running Treasury Portfolio Strategy")
    print("=" * 50)

    # Define strategy parameters for each asset
    strategy_params = {
        'SHY': {
            'short_window': 30,
            'long_window': 100,
            'position_size': 0.2,  # 20% position
            'position_method': POSITION_METHOD_FIXED
        },
        'IEI': {
            'short_window': 40,
            'long_window': 150,
            'position_size': 0.25,  # 25% position
            'position_method': POSITION_METHOD_RESIDUAL
        },
        'IEF': {
            'short_window': 50,
            'long_window': 200,
            'position_size': 0.3,  # 30% position
            'position_method': POSITION_METHOD_VOLATILITY
        },
        'TLT': {
            **best_params,  # Use optimized parameters
            'position_size': 0.4  # 40% position
        }
    }

    portfolio = TreasuryPortfolio(assets, strategy_params, strategy_class=AdvancedTrendStrategy)
    portfolio_returns, cumulative_portfolio = portfolio.run(data)

    if not portfolio_returns.empty:
        # Calculate portfolio performance
        portfolio_metrics = ParameterOptimizer.calculate_performance_metrics(portfolio_returns.dropna())
        print("Portfolio Strategy Performance:")
        print(pd.Series(portfolio_metrics))

        # Store portfolio strategy information
        optimal_strategies['Portfolio'] = {
            'params': strategy_params,
            'metrics': portfolio_metrics,
            'strategy_class': 'TreasuryPortfolio'
        }

        # Visualize portfolio performance
        plt.figure(figsize=(14, 7))
        cumulative_portfolio.plot(title='Treasury Portfolio Cumulative Returns')
        plt.xlabel('Date')
        plt.ylabel('Cumulative Return')
        plt.grid(True)
        plt.show()
    else:
        print("Portfolio strategy execution failed")


    # 8. Market Regime Analysis
    print("\n" + "=" * 50)
    print("Market Regime Analysis")
    print("=" * 50)

    if not yield_curve_data.empty:
        regime_detector = MarketRegimeDetector(yield_curve_data)
        regime_data = regime_detector.detect_regimes()

        if not optimized_results.empty and not regime_data.empty:
            # Calculate strategy performance under different market regimes
            regime_results = []
            for regime in ['steepening', 'inverting', 'neutral']:
                regime_idx = regime_data[regime_data['regime'] == regime].index
                common_idx = regime_idx.intersection(optimized_results.index)
                if not common_idx.empty:
                    regime_returns = optimized_results.loc[common_idx, 'strategy_return'].dropna()
                    if not regime_returns.empty:
                        metrics = ParameterOptimizer.calculate_performance_metrics(regime_returns)
                        regime_results.append({
                            'regime': regime,
                            **metrics
                        })

            if regime_results:
                regime_df = pd.DataFrame(regime_results)
                print("Strategy Performance Under Different Market Regimes:")
                print(regime_df)
            else:
                print("Cannot calculate performance under different market regimes")
        else:
            print("Missing necessary market regime data or strategy results")
    else:
        print("Missing yield curve data, skipping market regime analysis")

    # 9. Strategy Comparison
    print("\n" + "=" * 50)
    print("Strategy Performance Comparison")
    print("=" * 50)

    strategies = {}
    strategy_details = {}  # Store detailed strategy information

    # Add position management strategy results
    for method, results in strategy_results.items():
        if not results.empty:
            strategy_name = f'Position_{method}'
            strategies[strategy_name] = results['strategy_return']
            strategy_details[strategy_name] = {
                'params': {
                    'position_method': method,
                    'position_size': position_size
                },
                'metrics': ParameterOptimizer.calculate_performance_metrics(results['strategy_return'].dropna())
            }

    if not base_results.empty:
        strategy_name = 'Base'
        strategies[strategy_name] = base_results['strategy_return']
        strategy_details[strategy_name] = {
            'params': {
                'short_window': 50,
                'long_window': 200,
                'position_size': 1.0,
                'position_method': POSITION_METHOD_FIXED
            },
            'metrics': base_metrics
        }

    if not advanced_results.empty:
        strategy_name = 'Advanced'
        strategies[strategy_name] = advanced_results['strategy_return']
        strategy_details[strategy_name] = {
            'params': {
                'short_window': 50,
                'long_window': 200,
                'vol_lookback': 60,
                'stop_loss': 0.1,
                'position_size': 0.5,
                'position_method': POSITION_METHOD_VOLATILITY
            },
            'metrics': advanced_metrics
        }

    if not multi_tf_results.empty:
        strategy_name = 'MultiTimeframe'
        strategies[strategy_name] = multi_tf_results['strategy_return']
        strategy_details[strategy_name] = {
            'params': {
                'short_window': 50,
                'long_window': 200,
                'weekly_window': 20,
                'monthly_window': 6,
                'vol_lookback': 60,
                'stop_loss': 0.1,
                'position_size': 0.4,
                'position_method': POSITION_METHOD_SIGNAL_STRENGTH
            },
            'metrics': multi_tf_metrics
        }

    if not optimized_results.empty:
        strategy_name = 'Optimized'
        strategies[strategy_name] = optimized_results['strategy_return']
        strategy_details[strategy_name] = {
            'params': best_params,
            'metrics': ParameterOptimizer.calculate_performance_metrics(
                optimized_results['strategy_return'].dropna())
        }

    if not portfolio_returns.empty:
        strategy_name = 'Portfolio'
        strategies[strategy_name] = portfolio_returns
        strategy_details[strategy_name] = {
            'params': strategy_params,
            'metrics': portfolio_metrics
        }

    comparison_results = []
    for name, returns in strategies.items():
        if not returns.dropna().empty:
            metrics = ParameterOptimizer.calculate_performance_metrics(returns.dropna())
            comparison_results.append({
                'strategy': name,
                **metrics
            })

    if comparison_results:
        comparison_df = pd.DataFrame(comparison_results)
        print(comparison_df)

        # Visualize strategy comparison
        cumulative_returns = pd.DataFrame({
            name: (1 + returns).cumprod() for name, returns in strategies.items()
        }).dropna()

        if not cumulative_returns.empty:
            plt.figure(figsize=(14, 8))
            for col in cumulative_returns.columns:
                plt.plot(cumulative_returns.index, cumulative_returns[col], label=col)
            plt.title('Strategy Performance Comparison')
            plt.ylabel('Cumulative Returns')
            plt.legend()
            plt.grid(True)
            plt.show()
    else:
        print("No valid strategy results for comparison")

    # 10. Output Optimal Strategy Report
    print("\n" + "=" * 50)
    print("Optimal Strategy Report")
    print("=" * 50)

    # Find strategy with highest Sharpe ratio
    best_sharpe = -np.inf
    best_strategy_name = None

    for name, details in strategy_details.items():
        sharpe = details['metrics'].get('sharpe_ratio', -np.inf)
        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_strategy_name = name

    if best_strategy_name:
        best_details = strategy_details[best_strategy_name]
        print(f"Best Strategy: {best_strategy_name}")
        print(f"Sharpe Ratio: {best_sharpe:.4f}")

        # Generate and print detailed strategy description
        strategy_desc = generate_strategy_description(
            best_strategy_name,
            best_details['params'],
            best_details['metrics']
        )
        print(strategy_desc)
    else:
        print("No best strategy found")

    # Output detailed configuration for all strategies
    print("\n" + "=" * 50)
    print("All Strategy Configuration Summary")
    print("=" * 50)

    for name, details in strategy_details.items():
        print(f"\nStrategy: {name}")
        print("Parameter Configuration:")
        for param, value in details['params'].items():
            print(f"  {param}: {value}")

        print("\nPerformance Metrics:")
        for metric, value in details['metrics'].items():
            # Format specific metrics
            if metric in ['cumulative_return', 'annualized_return', 'max_drawdown']:
                value = f"{value * 100:.2f}%"
            elif metric == 'sharpe_ratio':
                value = f"{value:.4f}"
            print(f"  {metric}: {value}")


if __name__ == "__main__":
    main()