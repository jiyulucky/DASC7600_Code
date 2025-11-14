import pandas as pd
import numpy as np
import json
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import warnings
import os

warnings.filterwarnings('ignore')


class TrendFollowingStrategy:
    def __init__(self, long_window=100, short_window=20, position_size=0.5,
                 stop_loss=0.15, position_method='fixed'):
        self.long_window = long_window
        self.short_window = short_window
        self.position_size = position_size
        self.stop_loss = stop_loss
        self.position_method = position_method

    def calculate_signals(self, data):
        """Calculate dual moving average trading signals"""
        signals = pd.DataFrame(index=data.index)
        signals['price'] = data['USGG30YR_actual']

        # Calculate short-term and long-term moving averages
        signals['short_ma'] = signals['price'].rolling(window=self.short_window).mean()
        signals['long_ma'] = signals['price'].rolling(window=self.long_window).mean()

        # Generate trading signals
        signals['signal'] = 0
        signals['signal'][self.short_window:] = np.where(
            signals['short_ma'][self.short_window:] > signals['long_ma'][self.short_window:], 1, 0)

        return signals

    def backtest(self, data, initial_capital=10000):
        """Execute backtest"""
        signals = self.calculate_signals(data)
        portfolio = pd.DataFrame(index=signals.index)
        portfolio['price'] = signals['price']
        portfolio['signal'] = signals['signal']

        # Initialize portfolio values
        portfolio['holdings'] = 0
        portfolio['cash'] = initial_capital
        portfolio['total'] = initial_capital
        portfolio['returns'] = 0

        # Record peak value for drawdown calculation
        peak = initial_capital

        for i in range(1, len(portfolio)):
            current_signal = portfolio['signal'].iloc[i]
            prev_signal = portfolio['signal'].iloc[i - 1]
            price = portfolio['price'].iloc[i]
            prev_price = portfolio['price'].iloc[i - 1]

            # Calculate position size
            position_size = self.position_size if current_signal > 0 else 0

            # Calculate returns
            if prev_signal > 0:  # Holding position
                returns = (price - prev_price) / prev_price
                portfolio.loc[portfolio.index[i], 'returns'] = returns * position_size
            else:
                portfolio.loc[portfolio.index[i], 'returns'] = 0

            # Update portfolio value
            portfolio.loc[portfolio.index[i], 'total'] = portfolio['total'].iloc[i - 1] * (
                    1 + portfolio['returns'].iloc[i])

            # Update peak value
            peak = max(peak, portfolio['total'].iloc[i])

            # Stop-loss logic
            drawdown = (portfolio['total'].iloc[i] - peak) / peak
            if drawdown < -self.stop_loss and current_signal > 0:
                portfolio.loc[portfolio.index[i], 'signal'] = 0
                portfolio.loc[portfolio.index[i], 'returns'] = -0.02  # Stop-loss penalty

        return portfolio


class MachineLearningStrategy:
    def __init__(self, threshold=0.0, lookback_window=20, selection_method='dynamic'):
        self.threshold = threshold
        self.lookback_window = lookback_window
        self.selection_method = selection_method  # 'dynamic' or 'static'
        self.tenors = ['USGG2YR', 'USGG5YR', 'USGG10YR', 'USGG30YR']

    def calculate_signals(self, data, tenor='USGG30YR'):
        """Calculate trading signals based on predictions"""
        signals = pd.DataFrame(index=data.index)
        signals['price'] = data[f'{tenor}_actual']
        signals['pred'] = data[f'{tenor}_pred']

        # Generate trading signals: when predicted change exceeds threshold
        signals['pred_change'] = signals['pred'].pct_change()
        signals['signal'] = 0
        signals.loc[signals['pred_change'] > self.threshold, 'signal'] = 1
        signals.loc[signals['pred_change'] < -self.threshold, 'signal'] = 0

        return signals

    def calculate_tenor_performance(self, data, tenor, window=20):
        """Calculate performance of specific tenor over specified window"""
        if len(data) < window:
            return 0, 0

        # Calculate simple returns for this tenor
        returns = data[f'{tenor}_actual'].pct_change().rolling(window=window).mean().iloc[-1]

        # Calculate prediction accuracy (proportion where prediction direction matches actual direction)
        pred_direction = np.sign(data[f'{tenor}_pred'].diff())
        actual_direction = np.sign(data[f'{tenor}_actual'].diff())
        accuracy = (pred_direction == actual_direction).rolling(window=window).mean().iloc[-1]

        # Composite score (weights can be adjusted as needed)
        score = 0.7 * returns + 0.3 * accuracy
        return score, returns

    def select_best_tenor(self, data, current_date):
        """Select current best tenor"""
        if self.selection_method == 'static':
            # Static selection: always use 30-year tenor
            return 'USGG30YR'

        # Dynamic selection: choose best tenor based on recent performance
        recent_data = data[data.index <= current_date].tail(self.lookback_window)

        if len(recent_data) < 10:  # Ensure sufficient data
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
        """Execute backtest with multi-tenor switching capability"""
        portfolio = pd.DataFrame(index=data.index)

        # Initialize columns
        portfolio['selected_tenor'] = 'USGG30YR'
        portfolio['signal'] = 0
        portfolio['price'] = 0.0
        portfolio['returns'] = 0.0

        # Initialize portfolio values
        portfolio['holdings'] = 0
        portfolio['cash'] = initial_capital
        portfolio['total'] = initial_capital

        for i in range(1, len(portfolio)):
            current_date = portfolio.index[i]

            # Select best tenor
            selected_tenor = self.select_best_tenor(data, current_date)
            portfolio.loc[current_date, 'selected_tenor'] = selected_tenor

            # Get current price
            current_price = data.loc[current_date, f'{selected_tenor}_actual']
            portfolio.loc[current_date, 'price'] = current_price

            # Get previous day's price
            prev_date = portfolio.index[i - 1]
            prev_price = data.loc[prev_date, f'{selected_tenor}_actual']

            # Generate trading signals (based on predicted changes)
            current_pred = data.loc[current_date, f'{selected_tenor}_pred']
            prev_pred = data.loc[prev_date, f'{selected_tenor}_pred']
            pred_change = (current_pred - prev_pred) / prev_pred if prev_pred != 0 else 0

            # Generate signals
            if pred_change > self.threshold:
                portfolio.loc[current_date, 'signal'] = 1
            elif pred_change < -self.threshold:
                portfolio.loc[current_date, 'signal'] = 0
            else:
                # Maintain previous day's signal
                portfolio.loc[current_date, 'signal'] = portfolio.loc[prev_date, 'signal']

            # Calculate returns
            current_signal = portfolio.loc[current_date, 'signal']
            prev_signal = portfolio.loc[prev_date, 'signal']

            if prev_signal > 0:  # Holding position
                returns = (current_price - prev_price) / prev_price
                portfolio.loc[current_date, 'returns'] = returns
            else:
                portfolio.loc[current_date, 'returns'] = 0

            # Update portfolio value
            portfolio.loc[current_date, 'total'] = portfolio.loc[prev_date, 'total'] * (
                    1 + portfolio.loc[current_date, 'returns'])

        return portfolio


def calculate_performance(portfolio):
    """Calculate strategy performance metrics"""
    returns = portfolio['returns']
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
    """Transform prediction data format"""
    records = []
    for entry in json_data:
        record = {'date': entry['date']}

        # Process actual and predicted values for each tenor
        tenors = ['USGG2YR', 'USGG5YR', 'USGG10YR', 'USGG30YR']
        for tenor in tenors:
            actuals = entry.get(f'{tenor} Index_actuals', [])
            preds = entry.get(f'{tenor} Index_preds', [])

            # Take first value as daily value
            record[f'{tenor}_actual'] = actuals[0] if actuals else None
            record[f'{tenor}_pred'] = preds[0] if preds else None

        records.append(record)

    df = pd.DataFrame(records)
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)

    return df


def filter_date_range(data, start_date='2022-09-01', end_date='2025-08-31'):
    """Filter data for specified date range"""
    mask = (data.index >= start_date) & (data.index <= end_date)
    return data[mask]


def save_performance_results(performance_data, filename='strategy_performance.csv'):
    """Save performance metrics to CSV file"""
    # Create DataFrame
    performance_df = pd.DataFrame(performance_data).T

    # Add strategy type column
    performance_df['strategy_type'] = ['TrendFollowing' if 'TrendFollowing' in idx
                                       else 'MachineLearning' for idx in performance_df.index]

    # Reorder columns
    cols = ['strategy_type'] + [col for col in performance_df.columns if col != 'strategy_type']
    performance_df = performance_df[cols]

    # Save to CSV file
    performance_df.to_csv(filename, encoding='utf-8-sig')
    print(f"Performance metrics saved to: {filename}")

    return performance_df


def save_detailed_performance(ml_performances, tf_performance, filename='detailed_performance.txt'):
    """Save detailed performance report to text file"""
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("Strategy Performance Detailed Report\n")
        f.write("=" * 50 + "\n\n")

        f.write("1. TrendFollowing Strategy Performance:\n")
        f.write("-" * 30 + "\n")
        for key, value in tf_performance.items():
            f.write(f"{key}: {value:.4f}\n")

        f.write("\n2. MachineLearning Strategy Performance:\n")
        f.write("-" * 30 + "\n")
        for name, perf in ml_performances.items():
            f.write(f"\n{name}:\n")
            for key, value in perf.items():
                f.write(f"  {key}: {value:.4f}\n")

        # Sort by annualized return
        performance_data = {'TrendFollowing': tf_performance}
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
    """Save daily portfolio values for all strategies to CSV file"""
    # Create merged DataFrame
    portfolio_df = pd.DataFrame(index=tf_portfolio.index)
    portfolio_df['TrendFollowing'] = tf_portfolio['total']

    for name, portfolio in ml_portfolios.items():
        portfolio_df[f'ML_{name}'] = portfolio['total']

    # Save to CSV file
    portfolio_df.to_csv(filename, encoding='utf-8-sig')
    print(f"Portfolio value data saved to: {filename}")

    return portfolio_df


def analyze_tenor_usage(ml_portfolios, filename='tenor_usage_analysis.csv'):
    """Analyze tenor usage patterns"""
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

    # Create output directory
    output_dir = 'results'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Load eight different prediction datasets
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

            # Transform data format
            data = predictions_transformer(json_data)
            print(f"{name} data transformation completed, shape: {data.shape}")

            # Filter date range
            data = filter_date_range(data)
            print(f"{name} filtered data shape: {data.shape}")
            print(f"{name} data time range: {data.index.min()} to {data.index.max()}")

            all_data[name] = data

        except FileNotFoundError:
            print(f"Warning: {filename} file not found, skipping this dataset")
        except json.JSONDecodeError as e:
            print(f"Warning: {filename} JSON file format incorrect - {e}, skipping this dataset")
        except Exception as e:
            print(f"Warning: Problem loading {filename} - {e}, skipping this dataset")

    if not all_data:
        print("Error: No datasets successfully loaded")
        return

    print("\n==================================================")
    print("Running TrendFollowing Strategy (Using ETF Actual Data)")
    print("==================================================")

    # Use optimal parameter configuration
    optimal_params = {
        'long_window': 100,
        'short_window': 20,
        'position_size': 0.5,
        'stop_loss': 0.15,
        'position_method': 'fixed'
    }

    # Use actual data from first dataset for TrendFollowing strategy
    first_data_name = list(all_data.keys())[0]
    backtest_data = pd.DataFrame({
        'USGG30YR_actual': all_data[first_data_name]['USGG30YR_actual']
    })
    backtest_data = backtest_data.dropna()

    # Execute TrendFollowing strategy backtest
    tf_strategy = TrendFollowingStrategy(**optimal_params)
    tf_portfolio = tf_strategy.backtest(backtest_data)
    tf_performance = calculate_performance(tf_portfolio)

    print("TrendFollowing Strategy Performance:")
    for key, value in tf_performance.items():
        print(f"  {key}: {value:.4f}")

    print("\n==================================================")
    print("Running MachineLearning Strategy (Multi-Tenor Dynamic Selection)")
    print("==================================================")

    ml_performances = {}
    ml_portfolios = {}

    for name, data in all_data.items():
        print(f"\nRunning MachineLearning strategy on {name} dataset...")

        # Prepare backtest data (contains actual and predicted values for all tenors)
        ml_backtest_data = data.dropna()

        # Execute MachineLearning strategy backtest (dynamic tenor selection)
        ml_strategy = MachineLearningStrategy(threshold=0.001, lookback_window=20, selection_method='dynamic')
        ml_portfolio = ml_strategy.backtest(ml_backtest_data)
        ml_performance = calculate_performance(ml_portfolio)

        ml_performances[name] = ml_performance
        ml_portfolios[name] = ml_portfolio

        print(f"{name} MachineLearning Strategy Performance:")
        for key, value in ml_performance.items():
            print(f"  {key}: {value:.4f}")

        # Analyze tenor usage
        tenor_usage = ml_portfolio['selected_tenor'].value_counts()
        print("Tenor Usage:")
        for tenor, count in tenor_usage.items():
            percentage = count / len(ml_portfolio) * 100
            print(f"  {tenor}: {count} times ({percentage:.2f}%)")

    print("\n==================================================")
    print("Saving Performance Metrics Results")
    print("==================================================")

    # Combine all performance data
    performance_data = {'TrendFollowing': tf_performance}
    for name, perf in ml_performances.items():
        performance_data[f'ML_{name}'] = perf

    # Save performance metrics to CSV file
    csv_filename = os.path.join(output_dir, 'strategy_performance.csv')
    performance_df = save_performance_results(performance_data, csv_filename)

    # Save detailed performance report
    txt_filename = os.path.join(output_dir, 'detailed_performance.txt')
    save_detailed_performance(ml_performances, tf_performance, txt_filename)

    # Save portfolio value data
    portfolio_filename = os.path.join(output_dir, 'portfolio_values.csv')
    save_portfolio_values(tf_portfolio, ml_portfolios, portfolio_filename)

    # Save tenor usage analysis
    tenor_usage_filename = os.path.join(output_dir, 'tenor_usage_analysis.csv')
    analyze_tenor_usage(ml_portfolios, tenor_usage_filename)

    print("\n==================================================")
    print("Plotting Strategy Portfolio Value Curves")
    print("==================================================")

    # Plot portfolio value curves
    plt.figure(figsize=(16, 9))
    plt.plot(tf_portfolio.index, tf_portfolio['total'],
             label='TrendFollowing Strategy', linewidth=3, color='black')

    # Prepare different colors and styles for 8 ML strategies
    colors = ['red', 'green', 'blue', 'orange', 'purple', 'brown', 'pink', 'gray']
    linestyles = ['-', '--', '-.', ':', '-', '--', '-.', ':']

    for i, (name, portfolio) in enumerate(ml_portfolios.items()):
        plt.plot(portfolio.index, portfolio['total'],
                 label=f'ML {name}',
                 color=colors[i % len(colors)],
                 linestyle=linestyles[i % len(linestyles)],
                 alpha=0.8,
                 linewidth=2)

    plt.title('Strategy Performance Comparison (8 ML Models + TrendFollowing)', fontsize=14)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Portfolio Value', fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # Save chart
    chart_filename = os.path.join(output_dir, 'strategy_performance_chart.png')
    plt.savefig(chart_filename, dpi=300, bbox_inches='tight')
    print(f"Strategy portfolio value chart saved to: {chart_filename}")

    plt.show()

    # Output performance comparison table
    print("\nStrategy Performance Comparison:")
    print(performance_df.round(4))

    # Display sorted by annualized return
    print("\nSorted by Annualized Return:")
    sorted_performance = performance_df.sort_values('annualized_return', ascending=False)
    print(sorted_performance.round(4))

    # Output best strategy
    best_strategy = sorted_performance.index[0]
    best_return = sorted_performance.iloc[0]['annualized_return']
    print(f"\nBest Strategy: {best_strategy}, Annualized Return: {best_return:.4f}")

    print(f"\nAll result files saved to '{output_dir}' directory")


if __name__ == "__main__":
    main()