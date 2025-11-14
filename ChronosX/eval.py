import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from chronos import ChronosPipeline

# ----------------
# Config
# ----------------
DATA_PATH = '../Data_Preprocess/clean_data.csv'
MODEL_PATH = './output/finetune_treasury_base/final-checkpoint'
OUT_DIR = './eval_outputs_chronosx'

timestamp_col = 'Date'
target_col = 'USGG10YR Index'
look_back = 90
pred_len = 7

test_start_date = '2021-09-07'  # 测试期开始
test_days = 2000  # 测试100个7天周期

# ----------------
# Utils
# ----------------
def device_select():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_data(path):
    df = pd.read_csv(path)
    print("Bloomberg CSV head:")
    print(df.head(10))
    df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    df = df.sort_values(timestamp_col).reset_index(drop=True)
    return df

def build_window(df, end_idx):
    """构建单个预测窗口"""
    start = end_idx - look_back
    x_win = df[target_col].iloc[start:end_idx].to_numpy(dtype=np.float32)
    true_7 = df[target_col].iloc[end_idx:end_idx + pred_len].to_numpy(dtype=np.float32)
    return x_win, true_7

def predict_chronos(pipeline, x_90):
    """使用ChronosX模型进行预测"""
    # Convert to tensor and add batch dimension
    context = torch.tensor(x_90, dtype=torch.float32).unsqueeze(0)
    
    # Generate forecast
    with torch.no_grad():
        forecast = pipeline.predict(
            context=context,
            prediction_length=pred_len,
            num_samples=1
        )
    
    # Extract prediction (remove batch and sample dimensions)
    pred = forecast[0, 0, :].cpu().numpy()
    return pred

def metrics_all(actual_all, pred_all):
    """计算所有评估指标"""
    corr = np.corrcoef(actual_all, pred_all)[0, 1]
    mse  = np.mean((pred_all - actual_all) ** 2)
    mae  = np.mean(np.abs(pred_all - actual_all))
    mape = np.mean(np.abs((pred_all - actual_all) / (actual_all + 1e-9))) * 100.0
    
    # 方向准确率
    act_diff  = np.sign(np.diff(actual_all))
    pred_diff = np.sign(np.diff(pred_all))
    dir_acc   = np.mean(act_diff == pred_diff)
    
    # 波动率比率
    vol_ratio = np.std(pred_all) / (np.std(actual_all) + 1e-9)
    
    # IC (Information Coefficient) - Spearman相关系数
    ra = pd.Series(actual_all).rank(method='average').to_numpy()
    rp = pd.Series(pred_all).rank(method='average').to_numpy()
    ic = np.corrcoef(ra, rp)[0, 1]
    
    return {
        "Correlation": float(corr),
        "Direction_Accuracy": float(dir_acc),
        "Volatility_Ratio": float(vol_ratio),
        "IC": float(ic),
        "MSE": float(mse),
        "MAE": float(mae),
        "MAPE": float(mape),
    }

def bond_trading_backtest(actual_all, pred_all, dates_all):
    """美债交易策略回测"""
    results = []
    
    # 策略1: 方向性预测策略
    direction_signals = np.sign(np.diff(pred_all))  # 预测方向
    actual_returns = np.diff(actual_all)  # 实际收益率变化
    
    # 计算策略收益 (假设根据预测方向做多/做空)
    strategy_returns = direction_signals * actual_returns
    
    # 累计收益
    cumulative_returns = np.cumsum(strategy_returns)
    
    # 策略指标
    total_return = cumulative_returns[-1] if len(cumulative_returns) > 0 else 0
    win_rate = np.mean(strategy_returns > 0) if len(strategy_returns) > 0 else 0
    sharpe_ratio = np.mean(strategy_returns) / (np.std(strategy_returns) + 1e-9) * np.sqrt(252)
    max_drawdown = np.max(np.maximum.accumulate(cumulative_returns) - cumulative_returns)
    
    backtest_results = {
        "Total_Return_bps": total_return * 10000,  # 基点
        "Win_Rate": win_rate,
        "Sharpe_Ratio": sharpe_ratio,
        "Max_Drawdown_bps": max_drawdown * 10000,
        "Num_Trades": len(strategy_returns)
    }
    
    return backtest_results, cumulative_returns

def run():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = device_select()

    print("ChronosX Evaluation for US Treasury 10Y Yield Prediction")
    print("Loading treasury dataset...")
    
    df = load_data(DATA_PATH)
    print("Columns:")
    print(df.columns.tolist())
    print("Head:")
    print(df.head())

    print("Loading fine-tuned ChronosX model...")
    
    # Load the fine-tuned model
    pipeline = ChronosPipeline.from_pretrained(
        MODEL_PATH,
        device_map=device,
        torch_dtype=torch.bfloat16,
    )

    # 测试期数据
    test_start = pd.Timestamp(test_start_date)
    test_data = df[df[timestamp_col] >= test_start].reset_index(drop=True)
    
    print(f"Test period: {test_start.strftime('%Y-%m-%d')} onwards")
    print(f"Available test data: {len(test_data)} days")

    all_actual = []
    all_pred = []
    all_dates = []

    print("Evaluating on test data...")
    
    # 滚动预测
    for i in range(0, min(test_days * pred_len, len(test_data) - look_back - pred_len), pred_len):
        start_idx = i + look_back
        
        if start_idx + pred_len > len(test_data):
            break
            
        # 构建预测窗口
        x_90, actual = build_window(test_data, start_idx)

        # 预测
        pred = predict_chronos(pipeline, x_90)

        if len(actual) != pred_len or len(pred) != pred_len:
            continue

        # 保存结果
        all_actual.extend(actual)
        all_pred.extend(pred)
        
        # 保存对应日期
        pred_dates = test_data[timestamp_col].iloc[start_idx:start_idx + pred_len].tolist()
        all_dates.extend(pred_dates)

        # 绘制单次预测结果
        if i % (pred_len * 10) == 0:  # 每10个周期画一次
            date_str = test_data[timestamp_col].iloc[start_idx].strftime("%Y-%m-%d")
            mse = float(np.mean((pred - actual) ** 2))
            mae = float(np.mean(np.abs(pred - actual)))

            # Create predictions directory if it doesn't exist
            pred_dir = os.path.join(OUT_DIR, "predictions")
            os.makedirs(pred_dir, exist_ok=True)

            plt.figure(figsize=(10, 6))
            plt.plot(range(pred_len), actual, label="Actual", marker='o', linewidth=2)
            plt.plot(range(pred_len), pred, label="Predicted", marker='x', linewidth=2, linestyle='--')
            plt.title(f"USGG10YR Prediction - {date_str}\nMSE={mse:.6f}, MAE={mae:.4f}")
            plt.xlabel("Days ahead")
            plt.ylabel("10Y Treasury Yield (%)")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(pred_dir, f"prediction_{date_str}.png"), dpi=150)
            plt.close()

        if (i // pred_len + 1) % 10 == 0:
            print(f"Processed {i // pred_len + 1} prediction points")

    if len(all_actual) > 0:
        actual_all = np.array(all_actual)
        pred_all = np.array(all_pred)
        dates_all = all_dates

        print(f"\nProcessed {len(all_actual)} prediction points")

        # 计算评估指标
        metrics = metrics_all(actual_all, pred_all)
        
        # 交易策略回测
        backtest_results, cumulative_returns = bond_trading_backtest(actual_all, pred_all, dates_all)
        
        # 合并所有结果
        all_results = {**metrics, **backtest_results}
        
        # 保存结果
        pd.DataFrame([all_results]).to_csv(os.path.join(OUT_DIR, "metrics.csv"), index=False)
        
        print("\n=== USGG10YR Index Prediction Results (Chronos) ===")
        print("Prediction Accuracy Metrics:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.6f}")
            
        print("\nTrading Strategy Backtest:")
        for key, value in backtest_results.items():
            print(f"  {key}: {value:.6f}")

        # 创建综合可视化
        create_comprehensive_plots(actual_all, pred_all, dates_all, cumulative_returns, all_results)
        
        print("Creating comprehensive analysis plots...")
        print(f"\nComprehensive analysis plots saved to '{OUT_DIR}'")
        
        print("\n" + "="*60)
        print("Chronos evaluation completed!")
        print("="*60)
        print(f"Results saved to: {OUT_DIR}")
        print("Files generated:")
        print("  - metrics.csv")
        print("  - comprehensive_analysis.png")
        print("  - predictions/ (individual prediction plots)")
        
    else:
        print("No valid prediction windows were evaluated.")

def create_comprehensive_plots(actual_all, pred_all, dates_all, cumulative_returns, results):
    """创建综合分析图表"""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. 时间序列对比
    ax1 = axes[0, 0]
    ax1.plot(dates_all, actual_all, label='Actual', alpha=0.8, linewidth=1)
    ax1.plot(dates_all, pred_all, label='Predicted', alpha=0.8, linewidth=1)
    ax1.set_title('USGG10YR Index: Actual vs Predicted (ChronosX)')
    ax1.set_ylabel('Yield (%)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # 2. 散点图
    ax2 = axes[0, 1]
    ax2.scatter(actual_all, pred_all, alpha=0.6, s=20)
    min_val, max_val = min(actual_all.min(), pred_all.min()), max(actual_all.max(), pred_all.max())
    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
    ax2.set_xlabel('Actual Yield (%)')
    ax2.set_ylabel('Predicted Yield (%)')
    ax2.set_title(f'Prediction Accuracy\nCorrelation: {results["Correlation"]:.4f}')
    ax2.grid(True, alpha=0.3)
    
    # 3. 预测误差分布
    ax3 = axes[1, 0]
    errors = pred_all - actual_all
    ax3.hist(errors, bins=50, alpha=0.7, edgecolor='black')
    ax3.axvline(0, color='red', linestyle='--', alpha=0.8)
    ax3.set_xlabel('Prediction Error (Predicted - Actual)')
    ax3.set_ylabel('Frequency')
    ax3.set_title(f'Error Distribution\nMAE: {results["MAE"]:.4f}')
    ax3.grid(True, alpha=0.3)
    
    # 4. 交易策略累计收益
    ax4 = axes[1, 1]
    if len(cumulative_returns) > 0:
        ax4.plot(dates_all[1:], cumulative_returns, linewidth=2, color='green')
        ax4.set_xlabel('Date')
        ax4.set_ylabel('Cumulative Return (%)')
        ax4.set_title(f'Trading Strategy Performance\nSharpe: {results["Sharpe_Ratio"]:.4f}')
        ax4.grid(True, alpha=0.3)
        ax4.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "comprehensive_analysis.png"), dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == '__main__':
    run()
