import pandas as pd
import numpy as np
import json
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import warnings
import os
import yfinance as yf
from sklearn.model_selection import ParameterGrid

warnings.filterwarnings('ignore')

# ==================== Classes imported from TrendFollowing1-2-2 ====================
POSITION_METHOD_FIXED = 'fixed'
POSITION_METHOD_RESIDUAL = 'residual'
POSITION_METHOD_VOLATILITY = 'volatility'
POSITION_METHOD_SIGNAL_STRENGTH = 'signal_strength'


class BaseTrendStrategy:
    def __init__(self, short_window=50, long_window=200, asset='TLT',
                 position_size=1.0, position_method=POSITION_METHOD_FIXED):
        self.short_window = short_window
        self.long_window = long_window
        self.asset = asset
        self.position_size = position_size
        self.position_method = position_method
        self.transaction_cost = 0.0005

    def calculate_signals(self, data):
        if self.asset not in data.columns:
            print(f"Error: Data missing {self.asset} column")
            return pd.DataFrame()

        df = data[[self.asset]].copy()
        df.columns = ['price']

        df['short_ma'] = df['price'].rolling(self.short_window).mean()
        df['long_ma'] = df['price'].rolling(self.long_window).mean()
        df['signal'] = np.where(df['short_ma'] > df['long_ma'], 1, -1)
        df['signal_strength'] = (df['short_ma'] - df['long_ma']) / df['long_ma']
        df['return'] = df['price'].pct_change()
        df['volatility'] = df['return'].rolling(30).std()

        return df

    def apply_position_management(self, df):
        if self.position_method == POSITION_METHOD_FIXED:
            df['position'] = df['signal'] * self.position_size
        elif self.position_method == POSITION_METHOD_VOLATILITY:
            avg_vol = df['volatility'].mean()
            if avg_vol > 0:
                vol_factor = avg_vol / df['volatility']
                vol_factor = vol_factor.clip(0.5, 2.0)
                df['position'] = df['signal'] * self.position_size * vol_factor
            else:
                df['position'] = df['signal'] * self.position_size
        else:
            df['position'] = df['signal'] * self.position_size

        df['position'] = df['position'].clip(-1.0, 1.0)
        return df

    def backtest(self, data):
        df = self.calculate_signals(data)
        if df.empty:
            return pd.DataFrame()

        df = self.apply_position_management(df)
        df['strategy_return'] = df['position'].shift(1) * df['return']

        position_changes = df['position'].diff().abs()
        df.loc[position_changes > 0, 'strategy_return'] -= self.transaction_cost

        df['cumulative_strategy'] = (1 + df['strategy_return']).cumprod()
        df['cumulative_buy_hold'] = (1 + df['return']).cumprod()

        return df


class AdvancedTrendStrategy(BaseTrendStrategy):
    def __init__(self, short_window=50, long_window=200, asset='TLT',
                 vol_lookback=60, stop_loss=0.1, position_size=1.0,
                 position_method=POSITION_METHOD_FIXED):
        super().__init__(short_window, long_window, asset, position_size, position_method)
        self.vol_lookback = vol_lookback
        self.stop_loss = stop_loss

    def calculate_signals(self, data):
        df = super().calculate_signals(data)
        if df.empty:
            return pd.DataFrame()

        df['daily_vol'] = df['return'].rolling(self.vol_lookback).std()

        if self.stop_loss:
            df['cumulative_max'] = df['price'].cummax()
            df['drawdown'] = (df['cumulative_max'] - df['price']) / df['cumulative_max']
            df['signal'] = np.where(df['drawdown'] > self.stop_loss, 0, df['signal'])

        return df


class ParameterOptimizer:
    def __init__(self, strategy_class, param_grid, asset='TLT'):
        self.strategy_class = strategy_class
        self.param_grid = param_grid
        self.asset = asset

    @staticmethod
    def calculate_performance_metrics(returns):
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
        results = []
        best_metric = -np.inf
        best_params = None
        best_metrics = None

        for params in ParameterGrid(self.param_grid):
            try:
                strategy = self.strategy_class(asset=self.asset, **params)
                df = strategy.backtest(data)

                if df.empty or df['strategy_return'].dropna().empty:
                    continue

                metrics = self.calculate_performance_metrics(df['strategy_return'].dropna())
                result = {'params': params, 'metrics': metrics}
                results.append(result)

                if metrics.get(metric, -np.inf) > best_metric:
                    best_metric = metrics[metric]
                    best_params = params
                    best_metrics = metrics
            except Exception as e:
                print(f"Parameter optimization error: {e}")

        if not results:
            return pd.DataFrame(), None, None

        results_df = pd.DataFrame([{**r['params'], **r['metrics']} for r in results])
        return results_df, best_params, best_metrics


# ==================== Original pred_test9 classes ====================
class MachineLearningStrategy:
    def __init__(self, threshold=0.0, lookback_window=20, selection_method='dynamic'):
        self.threshold = threshold
        self.lookback_window = lookback_window
        self.selection_method = selection_method
        self.tenors = ['USGG2YR', 'USGG5YR', 'USGG10YR', 'USGG30YR']

    def calculate_signals(self, data, tenor='USGG30YR'):
        signals = pd.DataFrame(index=data.index)
        signals['price'] = data[f'{tenor}_actual']
        signals['pred'] = data[f'{tenor}_pred']

        signals['pred_change'] = signals['pred'].pct_change()
        signals['signal'] = 0
        signals.loc[signals['pred_change'] > self.threshold, 'signal'] = 1
        signals.loc[signals['pred_change'] < -self.threshold, 'signal'] = 0

        return signals

    def calculate_tenor_performance(self, data, tenor, window=20):
        if len(data) < window:
            return 0, 0

        returns = data[f'{tenor}_actual'].pct_change().rolling(window=window).mean().iloc[-1]
        pred_direction = np.sign(data[f'{tenor}_pred'].diff())
        actual_direction = np.sign(data[f'{tenor}_actual'].diff())
        accuracy = (pred_direction == actual_direction).rolling(window=window).mean().iloc[-1]

        score = 0.7 * returns + 0.3 * accuracy
        return score, returns

    def select_best_tenor(self, data, current_date):
        if self.selection_method == 'static':
            return 'USGG30YR'

        recent_data = data[data.index <= current_date].tail(self.lookback_window)
        if len(recent_data) < 10:
            return 'USGG30YR'

        best_tenor = 'USGG30YR'
        best_score = -float('inf')

        for tenor in self.tenors:
            score, returns = self.calculate_tenor_performance(recent_data, tenor)
            if score > best_score and not np.isnan(score):
                best_score = score
                best_tenor = tenor

        return best_tenor

    def backtest(self, data, initial_capital=10000):
        portfolio = pd.DataFrame(index=data.index)
        portfolio['selected_tenor'] = 'USGG30YR'
        portfolio['signal'] = 0
        portfolio['price'] = 0.0
        portfolio['returns'] = 0.0
        portfolio['holdings'] = 0
        portfolio['cash'] = initial_capital
        portfolio['total'] = initial_capital

        for i in range(1, len(portfolio)):
            current_date = portfolio.index[i]
            selected_tenor = self.select_best_tenor(data, current_date)
            portfolio.loc[current_date, 'selected_tenor'] = selected_tenor

            current_price = data.loc[current_date, f'{selected_tenor}_actual']
            portfolio.loc[current_date, 'price'] = current_price

            prev_date = portfolio.index[i - 1]
            prev_price = data.loc[prev_date, f'{selected_tenor}_actual']

            current_pred = data.loc[current_date, f'{selected_tenor}_pred']
            prev_pred = data.loc[prev_date, f'{selected_tenor}_pred']
            pred_change = (current_pred - prev_pred) / prev_pred if prev_pred != 0 else 0

            if pred_change > self.threshold:
                portfolio.loc[current_date, 'signal'] = 1
            elif pred_change < -self.threshold:
                portfolio.loc[current_date, 'signal'] = 0
            else:
                portfolio.loc[current_date, 'signal'] = portfolio.loc[prev_date, 'signal']

            current_signal = portfolio.loc[current_date, 'signal']
            prev_signal = portfolio.loc[prev_date, 'signal']

            if prev_signal > 0:
                returns = (current_price - prev_price) / prev_price
                portfolio.loc[current_date, 'returns'] = returns
            else:
                portfolio.loc[current_date, 'returns'] = 0

            portfolio.loc[current_date, 'total'] = portfolio.loc[prev_date, 'total'] * (
                    1 + portfolio.loc[current_date, 'returns'])

        return portfolio


def calculate_performance(portfolio, return_col='returns'):
    """Calculate strategy performance metrics, supporting different return column names"""
    # Check if return column exists
    if return_col not in portfolio.columns:
        # Try to find available return column
        possible_cols = ['strategy_return', 'return', 'returns']
        for col in possible_cols:
            if col in portfolio.columns:
                return_col = col
                break
        else:
            # If no return column found, return default values
            print(f"Warning: No return column found, using default values")
            return {
                'cumulative_return': 0,
                'annualized_return': 0,
                'volatility': 0,
                'sharpe_ratio': 0,
                'max_drawdown': 0
            }

    returns = portfolio[return_col]
    total_return = portfolio['total'].iloc[-1] / portfolio['total'].iloc[0] - 1
    annualized_return = (1 + total_return) ** (252 / len(portfolio)) - 1
    volatility = returns.std() * np.sqrt(252)
    sharpe_ratio = annualized_return / volatility if volatility > 0 else 0
    max_drawdown = (portfolio['total'] / portfolio['total'].expanding().max() - 1).min()

    return {
        'cumulative_return': total_return,
        'annualized_return': annualized_return,
        'volatility': volatility,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown
    }


def predictions_transformer(json_data):
    records = []
    for entry in json_data:
        record = {'date': entry['date']}
        tenors = ['USGG2YR', 'USGG5YR', 'USGG10YR', 'USGG30YR']
        for tenor in tenors:
            actuals = entry.get(f'{tenor} Index_actuals', [])
            preds = entry.get(f'{tenor} Index_preds', [])
            record[f'{tenor}_actual'] = actuals[0] if actuals else None
            record[f'{tenor}_pred'] = preds[0] if preds else None
        records.append(record)

    df = pd.DataFrame(records)
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)
    return df


def filter_date_range(data, start_date='2022-09-01', end_date='2025-08-31'):
    mask = (data.index >= start_date) & (data.index <= end_date)
    return data[mask]


def save_performance_results(performance_data, filename='strategy_performance.csv'):
    performance_df = pd.DataFrame(performance_data).T
    performance_df['strategy_type'] = ['OptimizedTrendFollowing' if 'OptimizedTrendFollowing' in idx
                                       else 'MachineLearning' for idx in performance_df.index]
    cols = ['strategy_type'] + [col for col in performance_df.columns if col != 'strategy_type']
    performance_df = performance_df[cols]
    performance_df.to_csv(filename, encoding='utf-8-sig')
    print(f"Performance metrics saved to: {filename}")
    return performance_df


def save_detailed_performance(ml_performances, tf_performance, filename='detailed_performance.txt'):
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("Strategy Performance Detailed Report\n")
        f.write("=" * 50 + "\n\n")
        f.write("1. OptimizedTrendFollowing Strategy Performance:\n")
        f.write("-" * 30 + "\n")
        for key, value in tf_performance.items():
            f.write(f"{key}: {value:.4f}\n")

        f.write("\n2. MachineLearning Strategy Performance:\n")
        f.write("-" * 30 + "\n")
        for name, perf in ml_performances.items():
            f.write(f"\n{name}:\n")
            for key, value in perf.items():
                f.write(f"  {key}: {value:.4f}\n")

        performance_data = {'OptimizedTrendFollowing': tf_performance}
        for name, perf in ml_performances.items():
            performance_data[f'ML_{name}'] = perf

        performance_df = pd.DataFrame(performance_data).T
        sorted_performance = performance_df.sort_values('annualized_return', ascending=False)

        f.write("\n3. Sorted by Annualized Return:\n")
        f.write("-" * 30 + "\n")
        for strategy, row in sorted_performance.iterrows():
            f.write(f"{strategy}: {row['annualized_return']:.4f}\n")

        best_strategy = sorted_performance.index[0]
        best_return = sorted_performance.iloc[0]['annualized_return']
        f.write(f"\nBest Strategy: {best_strategy}, Annualized Return: {best_return:.4f}\n")

    print(f"Detailed performance report saved to: {filename}")


def save_portfolio_values(tf_portfolio, ml_portfolios, filename='portfolio_values.csv'):
    portfolio_df = pd.DataFrame(index=tf_portfolio.index)

    # Fix: Use correct column name 'total' instead of 'cumulative_strategy'
    portfolio_df['OptimizedTrendFollowing'] = tf_portfolio['total']

    for name, portfolio in ml_portfolios.items():
        portfolio_df[f'ML_{name}'] = portfolio['total']

    portfolio_df.to_csv(filename, encoding='utf-8-sig')
    print(f"Strategy portfolio value data saved to: {filename}")
    return portfolio_df


def analyze_tenor_usage(ml_portfolios, filename='tenor_usage_analysis.csv'):
    tenor_usage = {}
    for name, portfolio in ml_portfolios.items():
        usage = portfolio['selected_tenor'].value_counts()
        tenor_usage[name] = usage

    usage_df = pd.DataFrame(tenor_usage).fillna(0)
    usage_df.to_csv(filename, encoding='utf-8-sig')
    print(f"Tenor usage analysis saved to: {filename}")
    return usage_df


def main():
    print("==================================================")
    print("Loading Prediction Data")
    print("==================================================")

    output_dir = 'results'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    datasets = {
        'transformer': 'predictions_transformer.json',
        'informer': 'predictions_informer.json',
        'timekan': 'predictions_timekan.json',
        'autoformer': 'predictions_autoformer.json',
        'itfkan': 'predictions_itfkan.json',
        'chronosx': 'predictions_chronosx.json',
        'ARIMA': 'predictions_ARIMA.json',
        'GARCH': 'predictions_GARCH.json'
    }

    all_data = {}
    for name, filename in datasets.items():
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            print(f"Successfully loaded {filename}, containing {len(json_data)} records")

            data = predictions_transformer(json_data)
            print(f"{name} data transformation completed, shape: {data.shape}")

            data = filter_date_range(data)
            print(f"{name} filtered data shape: {data.shape}")
            print(f"{name} data time range: {data.index.min()} to {data.index.max()}")

            all_data[name] = data
        except Exception as e:
            print(f"Warning: Problem loading {filename} - {e}, skipping this dataset")

    if not all_data:
        print("Error: No datasets successfully loaded")
        return

    print("\n==================================================")
    print("Running OptimizedTrendFollowing Strategy")
    print("==================================================")

    # Use optimized parameters
    optimal_params = {
        'short_window': 50,
        'long_window': 200,
        'vol_lookback': 60,
        'stop_loss': 0.1,
        'position_size': 0.3,
        'position_method': POSITION_METHOD_VOLATILITY
    }

    # Use actual data from first dataset for OptimizedTrendFollowing strategy
    first_data_name = list(all_data.keys())[0]

    # Convert yield data to price data (use negative values to simulate price changes)
    backtest_data = pd.DataFrame({
        'TLT': -all_data[first_data_name]['USGG30YR_actual']  # Use negative values to simulate price
    })
    backtest_data = backtest_data.dropna()

    # Execute OptimizedTrendFollowing strategy backtest
    tf_strategy = AdvancedTrendStrategy(**optimal_params)
    tf_portfolio = tf_strategy.backtest(backtest_data)

    # Fix: Correctly calculate portfolio value curve
    initial_capital = 10000
    if 'strategy_return' in tf_portfolio.columns:
        # Calculate cumulative returns
        cumulative_returns = (1 + tf_portfolio['strategy_return'].fillna(0)).cumprod()
        tf_portfolio['total'] = initial_capital * cumulative_returns
    else:
        # If no strategy return column, use default value
        tf_portfolio['total'] = initial_capital

    # Fix: Specify correct return column name for OptimizedTrendFollowing strategy
    tf_performance = calculate_performance(tf_portfolio, return_col='strategy_return')

    print("OptimizedTrendFollowing Strategy Performance:")
    for key, value in tf_performance.items():
        print(f"  {key}: {value:.4f}")

    print("\n==================================================")
    print("Running MachineLearning Strategy (Multi-Tenor Dynamic Selection)")
    print("==================================================")

    ml_performances = {}
    ml_portfolios = {}

    for name, data in all_data.items():
        print(f"\nRunning MachineLearning strategy on {name} dataset...")

        ml_backtest_data = data.dropna()
        ml_strategy = MachineLearningStrategy(threshold=0.001, lookback_window=20, selection_method='dynamic')
        ml_portfolio = ml_strategy.backtest(ml_backtest_data)
        # Use default return column name 'returns' for MachineLearning strategy
        ml_performance = calculate_performance(ml_portfolio, return_col='returns')

        ml_performances[name] = ml_performance
        ml_portfolios[name] = ml_portfolio

        print(f"{name} MachineLearning Strategy Performance:")
        for key, value in ml_performance.items():
            print(f"  {key}: {value:.4f}")

        tenor_usage = ml_portfolio['selected_tenor'].value_counts()
        print("Tenor Usage:")
        for tenor, count in tenor_usage.items():
            percentage = count / len(ml_portfolio) * 100
            print(f"  {tenor}: {count} times ({percentage:.2f}%)")

    print("\n==================================================")
    print("Saving Performance Metrics Results")
    print("==================================================")

    performance_data = {'OptimizedTrendFollowing': tf_performance}
    for name, perf in ml_performances.items():
        performance_data[f'ML_{name}'] = perf

    csv_filename = os.path.join(output_dir, 'strategy_performance.csv')
    performance_df = save_performance_results(performance_data, csv_filename)

    txt_filename = os.path.join(output_dir, 'detailed_performance.txt')
    save_detailed_performance(ml_performances, tf_performance, txt_filename)

    portfolio_filename = os.path.join(output_dir, 'portfolio_values.csv')
    save_portfolio_values(tf_portfolio, ml_portfolios, portfolio_filename)

    tenor_usage_filename = os.path.join(output_dir, 'tenor_usage_analysis.csv')
    analyze_tenor_usage(ml_portfolios, tenor_usage_filename)

    print("\n==================================================")
    print("Plotting Strategy Portfolio Value Curves")
    print("==================================================")

    plt.figure(figsize=(16, 9))
    plt.plot(tf_portfolio.index, tf_portfolio['total'],
             label='OptimizedTrendFollowing Strategy', linewidth=3, color='black')

    colors = ['red', 'green', 'blue', 'orange', 'purple', 'brown', 'pink', 'gray']
    linestyles = ['-', '--', '-.', ':', '-', '--', '-.', ':']

    for i, (name, portfolio) in enumerate(ml_portfolios.items()):
        plt.plot(portfolio.index, portfolio['total'],
                 label=f'ML {name}',
                 color=colors[i % len(colors)],
                 linestyle=linestyles[i % len(linestyles)],
                 alpha=0.8,
                 linewidth=2)

    plt.title('Strategy Performance Comparison (8 ML Models + OptimizedTrendFollowing)', fontsize=14)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Portfolio Value', fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    chart_filename = os.path.join(output_dir, 'strategy_performance_chart.png')
    plt.savefig(chart_filename, dpi=300, bbox_inches='tight')
    print(f"Strategy portfolio value chart saved to: {chart_filename}")
    plt.show()

    print("\nStrategy Performance Comparison:")
    print(performance_df.round(4))

    sorted_performance = performance_df.sort_values('annualized_return', ascending=False)
    print("\nSorted by Annualized Return:")
    print(sorted_performance.round(4))

    best_strategy = sorted_performance.index[0]
    best_return = sorted_performance.iloc[0]['annualized_return']
    print(f"\nBest Strategy: {best_strategy}, Annualized Return: {best_return:.4f}")

    print(f"\nAll result files saved to '{output_dir}' directory")


if __name__ == "__main__":
    main()