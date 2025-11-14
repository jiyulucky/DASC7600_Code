import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import math
import warnings

warnings.filterwarnings('ignore')

# ----------------
# Config
# ----------------
DATA_PATH = '../Data_Preprocess/clean_data.csv'
MODEL_PATH = './artifacts_patchtst/model.pt'
SCALER_PATH = './artifacts_patchtst/scaler.json'
OUT_DIR = './eval_outputs_patchtst'

timestamp_col = 'Date'
target_col = 'USGG10YR Index'
look_back = 90
pred_len = 7

test_start_date = '2021-09-07'  # 测试期开始
test_days = 100  # 测试100个7天周期

# ----------------
# Model Components (需要重新定义以便加载模型)
# ----------------
class PatchEmbedding(nn.Module):
    """Patch embedding layer for time series"""
    def __init__(self, seq_len, patch_len, stride, d_model):
        super().__init__()
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model
        
        # Calculate number of patches
        self.num_patches = (seq_len - patch_len) // stride + 1
        
        # Linear projection for each patch
        self.patch_projection = nn.Linear(patch_len, d_model)
        
    def forward(self, x):
        # x shape: [batch_size, seq_len, n_features]
        batch_size, seq_len, n_features = x.shape
        
        # Create patches for each feature separately
        patches = []
        for i in range(self.num_patches):
            start_idx = i * self.stride
            end_idx = start_idx + self.patch_len
            patch = x[:, start_idx:end_idx, :]  # [batch_size, patch_len, n_features]
            patches.append(patch)
        
        # Stack patches: [batch_size, num_patches, patch_len, n_features]
        patches = torch.stack(patches, dim=1)
        
        # Reshape for processing: [batch_size * num_patches * n_features, patch_len]
        patches_reshaped = patches.reshape(-1, self.patch_len)
        
        # Apply linear projection: [batch_size * num_patches * n_features, d_model]
        embedded_patches = self.patch_projection(patches_reshaped)
        
        # Reshape back: [batch_size, num_patches * n_features, d_model]
        embedded_patches = embedded_patches.reshape(batch_size, self.num_patches * n_features, self.d_model)
        
        return embedded_patches

class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        # x shape: [batch_size, seq_len, d_model]
        batch_size, seq_len, d_model = x.shape
        return x + self.pe[:seq_len, :].unsqueeze(0).expand(batch_size, -1, -1)

class PatchTST(nn.Module):
    """PatchTST model for US Treasury yield forecasting"""
    def __init__(self, seq_len, pred_len, n_features, patch_len=10, stride=5, 
                 d_model=128, n_heads=8, n_layers=4, d_ff=256, dropout=0.1):
        super().__init__()
        
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_features = n_features
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model
        
        # Patch embedding
        self.patch_embedding = PatchEmbedding(seq_len, patch_len, stride, d_model)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # Feature attention mechanism
        self.feature_attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        
        # Output projection layers
        self.flatten = nn.Flatten()
        
        # Calculate the flattened dimension after transformer
        num_patches = (seq_len - patch_len) // stride + 1
        flattened_dim = num_patches * n_features * d_model
        
        self.output_projection = nn.Sequential(
            nn.Linear(flattened_dim, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_ff // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff // 2, pred_len)
        )
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        # x shape: [batch_size, seq_len, n_features]
        
        # Patch embedding
        embedded_patches = self.patch_embedding(x)  # [batch_size, num_patches * n_features, d_model]
        
        # Add positional encoding
        embedded_patches = self.pos_encoding(embedded_patches)
        
        # Apply layer normalization
        embedded_patches = self.layer_norm(embedded_patches)
        
        # Transformer encoder
        encoded = self.transformer_encoder(embedded_patches)  # [batch_size, num_patches * n_features, d_model]
        
        # Feature attention (self-attention across patches)
        attended, _ = self.feature_attention(encoded, encoded, encoded)
        
        # Residual connection
        attended = attended + encoded
        
        # Flatten and project to output
        flattened = self.flatten(attended)  # [batch_size, num_patches * n_features * d_model]
        output = self.output_projection(flattened)  # [batch_size, pred_len]
        
        return output

# ----------------
# Utils
# ----------------
def device_select():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_scaler(path):
    d = json.load(open(path, 'r'))
    mean = np.array(d['mean'], dtype=np.float32)
    std = np.array(d['std'], dtype=np.float32)
    feat_cols = d['feat_cols']
    return mean, std, feat_cols

def load_data(path):
    df = pd.read_csv(path)
    print("Bloomberg CSV head:")
    print(df.head(10))
    df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    df = df.sort_values(timestamp_col).reset_index(drop=True)
    return df

def std_apply(x_90, mean, std):
    """标准化90天输入窗口"""
    x = x_90.astype(np.float32)
    x2d = x.reshape(-1, x.shape[-1])
    z = (x2d - mean) / std
    z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    return z.reshape(1, look_back, x.shape[-1])

def build_window(df, feat_cols, end_idx):
    """构建单个预测窗口"""
    start = end_idx - look_back
    x_win = df[feat_cols].iloc[start:end_idx].to_numpy(dtype=np.float32)
    true_7 = df[target_col].iloc[end_idx:end_idx + pred_len].to_numpy(dtype=np.float32)
    return x_win, true_7

def predict(model, xs, device):
    """使用模型进行预测"""
    xb = torch.from_numpy(xs).to(device)  # (1, 90, F)

    with torch.no_grad():
        pred = model(xb)  # (1, 7)
        pred = pred.squeeze(0).cpu().numpy()  # (7,)
    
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

def create_comprehensive_plots(actual_all, pred_all, dates_all, cumulative_returns, results):
    """创建综合分析图表"""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. 时间序列对比
    ax1 = axes[0, 0]
    ax1.plot(dates_all, actual_all, label='Actual', alpha=0.8, linewidth=1)
    ax1.plot(dates_all, pred_all, label='Predicted', alpha=0.8, linewidth=1)
    ax1.set_title('USGG10YR Index: Actual vs Predicted (PatchTST)')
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
    
    print(f"\nComprehensive analysis plots saved to '{OUT_DIR}'")

def run():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = device_select()

    # 加载模型
    ckpt = torch.load(MODEL_PATH, map_location=device)
    mean, std, feat_cols = load_scaler(SCALER_PATH)

    model = PatchTST(
        seq_len=ckpt['seq_len'],
        pred_len=ckpt['pred_len'],
        n_features=ckpt['n_features'],
        patch_len=ckpt['patch_len'],
        stride=ckpt['stride'],
        d_model=ckpt['d_model'],
        n_heads=ckpt['n_heads'],
        n_layers=ckpt['n_layers'],
        d_ff=ckpt['d_ff'],
        dropout=ckpt['dropout']
    ).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()

    print(f"Loaded PatchTST model with {sum(p.numel() for p in model.parameters()):,} parameters")
    print(f"Patch configuration: patch_len={ckpt['patch_len']}, stride={ckpt['stride']}")

    df = load_data(DATA_PATH)

    # 测试期数据
    test_start = pd.Timestamp(test_start_date)
    test_data = df[df[timestamp_col] >= test_start].reset_index(drop=True)
    
    print(f"Test period: {test_start.strftime('%Y-%m-%d')} onwards")
    print(f"Available test data: {len(test_data)} days")

    all_actual = []
    all_pred = []
    all_dates = []

    # 滚动预测
    for i in range(0, min(test_days * pred_len, len(test_data) - look_back - pred_len), pred_len):
        start_idx = i + look_back
        
        if start_idx + pred_len > len(test_data):
            break
            
        # 构建预测窗口
        x_90, actual = build_window(test_data, feat_cols, start_idx)
        xs = std_apply(x_90, mean, std)

        # 预测
        pred = predict(model, xs, device)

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

            plt.figure(figsize=(10, 6))
            plt.plot(range(pred_len), actual, label="Actual", marker='o', linewidth=2)
            plt.plot(range(pred_len), pred, label="Predicted", marker='x', linewidth=2, linestyle='--')
            plt.title(f"USGG10YR Prediction (PatchTST) - {date_str}\nMSE={mse:.6f}, MAE={mae:.4f}")
            plt.xlabel("Days ahead")
            plt.ylabel("10Y Treasury Yield (%)")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"prediction_{date_str}.png"), dpi=150)
            plt.close()

    if len(all_actual) > 0:
        actual_all = np.array(all_actual)
        pred_all = np.array(all_pred)
        dates_all = all_dates

        # 计算评估指标
        metrics = metrics_all(actual_all, pred_all)
        
        # 交易策略回测
        backtest_results, cumulative_returns = bond_trading_backtest(actual_all, pred_all, dates_all)
        
        # 合并所有结果
        all_results = {**metrics, **backtest_results}
        
        # 保存结果
        pd.DataFrame([all_results]).to_csv(os.path.join(OUT_DIR, "metrics.csv"), index=False)
        
        print("\n=== USGG10YR Index Prediction Results (PatchTST) ===")
        print("Prediction Accuracy Metrics:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.6f}")
            
        print("\nTrading Strategy Backtest:")
        for key, value in backtest_results.items():
            print(f"  {key}: {value:.6f}")

        # 创建综合可视化
        create_comprehensive_plots(actual_all, pred_all, dates_all, cumulative_returns, all_results)
        
    else:
        print("No valid prediction windows were evaluated.")

if __name__ == '__main__':
    run()
