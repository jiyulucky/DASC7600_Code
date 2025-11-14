import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from TimeKAN import AttentiveResidualTimeKAN

# ----------------
# Config
# ----------------
DATA_PATH = '../../Data_Preprocess/clean_data.csv'
SAVE_DIR = './artifacts_timekan'
MODEL_PATH = os.path.join(SAVE_DIR, 'model.pt')
SCALER_PATH = os.path.join(SAVE_DIR, 'scaler.json')

timestamp_col = 'Date'
target_col = 'USGG10YR Index'

look_back = 90
pred_len = 7

batch_size = 32
epochs = 100
lr = 1e-4
seed = 114514

# early stopping
patience = 15
min_delta = 0.0

# ----------------
# Utils
# ----------------
def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)

def device_select():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def build_dirs():
    os.makedirs(SAVE_DIR, exist_ok=True)

def load_data(path):
    df = pd.read_csv(path)
    print("Bloomberg CSV head:")
    print(df.head(10))
    df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    df = df.sort_values(timestamp_col).reset_index(drop=True)
    return df

def split_by_dates(df):
    # 使用推荐的时间分割：Train: 2000-2017, Val: 2017-2021, Test: 2021-2025
    tr_start = pd.Timestamp('2000-01-31')
    tr_end   = pd.Timestamp('2017-11-14')
    va_start = pd.Timestamp('2017-11-15')
    va_end   = pd.Timestamp('2021-09-06')

    df_tr = df[(df[timestamp_col] >= tr_start) & (df[timestamp_col] <= tr_end)].reset_index(drop=True)
    df_va = df[(df[timestamp_col] >= va_start) & (df[timestamp_col] <= va_end)].reset_index(drop=True)
    
    print(f"Training data: {len(df_tr)} records ({tr_start.strftime('%Y-%m-%d')} to {tr_end.strftime('%Y-%m-%d')})")
    print(f"Validation data: {len(df_va)} records ({va_start.strftime('%Y-%m-%d')} to {va_end.strftime('%Y-%m-%d')})")
    
    return df_tr, df_va

def feature_cols(df):
    # 排除日期和目标列，使用所有其他特征
    cols = [c for c in df.columns if c != timestamp_col and c != target_col]
    print(f"Feature columns ({len(cols)}): {cols}")
    return cols

def standardize_fit(X_3d):
    """标准化训练数据并返回均值和标准差"""
    N, T, F = X_3d.shape
    X2d = X_3d.reshape(N * T, F)
    mean = np.nanmean(X2d, axis=0)
    std = np.nanstd(X2d, axis=0)
    std[std == 0] = 1.0
    mean = np.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0)
    std  = np.nan_to_num(std,  nan=1.0, posinf=1.0, neginf=1.0)
    return mean, std

def standardize_apply(X_3d, mean, std):
    """应用标准化"""
    return np.nan_to_num((X_3d - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)

def build_windows(df, feat_cols):
    """构建90天输入 -> 7天输出的时间窗口"""
    X_list, y_list, b_list = [], [], []
    f = df[feat_cols].to_numpy(dtype=np.float32)
    y = df[target_col].to_numpy(dtype=np.float32)
    
    for t in range(look_back, len(df) - pred_len + 1):
        X_list.append(f[t - look_back:t])           # (90, F)
        y_list.append(y[t:t + pred_len])            # (7,)
        b_list.append(y[t - 1])                     # baseline scalar (前一天的收益率)
    
    X = np.stack(X_list, axis=0)
    Y = np.stack(y_list, axis=0)
    B = np.array(b_list, dtype=np.float32)
    
    print(f"Built {len(X)} windows: X{X.shape}, Y{Y.shape}, B{B.shape}")
    return X, Y, B

class TSSet(torch.utils.data.Dataset):
    def __init__(self, X, y, b):
        self.X = torch.from_numpy(X)                # (N, 90, F)
        self.y = torch.from_numpy(y)                # (N, 7)
        self.b = torch.from_numpy(b).unsqueeze(1)   # (N, 1)
    def __len__(self):
        return self.X.shape[0]
    def __getitem__(self, i):
        return self.X[i], self.y[i], self.b[i]

# ----------------
# Train
# ----------------
def run():
    set_seed(seed)
    build_dirs()
    device = device_select()
    print(f"Using device: {device}")

    df = load_data(DATA_PATH)
    df_tr, df_va = split_by_dates(df)
    feats = feature_cols(df)

    Xtr, Ytr, Btr = build_windows(df_tr, feats)
    Xva, Yva, Bva = build_windows(df_va, feats)

    # 标准化特征
    mean, std = standardize_fit(Xtr)
    Xtr = standardize_apply(Xtr, mean, std)
    Xva = standardize_apply(Xva, mean, std)

    # 保存标准化参数
    scaler = {'mean': mean.tolist(), 'std': std.tolist(), 'feat_cols': feats}
    with open(SCALER_PATH, 'w') as f:
        json.dump(scaler, f)

    train_set = TSSet(Xtr, Ytr, Btr)
    val_set   = TSSet(Xva, Yva, Bva)
    dl_tr = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=True)
    dl_va = torch.utils.data.DataLoader(val_set, batch_size=batch_size, shuffle=False, drop_last=False)

    # 初始化模型
    model = AttentiveResidualTimeKAN(
        look_back=look_back, pred_len=pred_len, n_features=Xtr.shape[2]
    ).to(device)
    
    print(f"Model initialized with {sum(p.numel() for p in model.parameters()):,} parameters")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.MSELoss()

    best_val = float('inf')
    no_improve = 0

    print(f"\nStarting training for {epochs} epochs...")
    print(f"Training samples: {len(train_set)}, Validation samples: {len(val_set)}")

    for ep in range(epochs):
        model.train()
        tot = 0.0
        cnt = 0
        for xb, yb, bb in dl_tr:
            xb = xb.to(device)
            yb = yb.to(device)
            bb = bb.to(device)

            Bsz = xb.size(0)
            bb_full = bb.view(Bsz, 1, 1).expand(Bsz, pred_len, 1)

            opt.zero_grad()
            yhat, _ = model(xb, bb_full)        # (B, 7, 1) or (B, 7)
            if yhat.dim() == 3 and yhat.size(-1) == 1:
                yhat = yhat.squeeze(-1)         # (B, 7)

            loss = loss_fn(yhat, yb)
            loss.backward()
            opt.step()

            tot += loss.item() * Bsz
            cnt += Bsz
        tr_loss = tot / max(1, cnt)

        # 验证
        model.eval()
        vtot = 0.0
        vcnt = 0
        with torch.no_grad():
            for xb, yb, bb in dl_va:
                xb = xb.to(device)
                yb = yb.to(device)
                bb = bb.to(device)
                Bsz = xb.size(0)
                bb_full = bb.view(Bsz, 1, 1).expand(Bsz, pred_len, 1)
                yhat, _ = model(xb, bb_full)
                if yhat.dim() == 3 and yhat.size(-1) == 1:
                    yhat = yhat.squeeze(-1)
                vloss = loss_fn(yhat, yb)
                vtot += vloss.item() * Bsz
                vcnt += Bsz
        va_loss = vtot / max(1, vcnt)

        # Early stopping
        improved = va_loss + min_delta < best_val
        if improved:
            best_val = va_loss
            no_improve = 0
            torch.save({
                'state_dict': model.state_dict(),
                'look_back': look_back,
                'n_features': Xtr.shape[2],
                'prediction_steps': pred_len,
                'target_column': target_col,
                'feature_columns': feats
            }, MODEL_PATH)
            print(f"epoch={ep+1}/{epochs} train_loss={tr_loss:.6f} val_loss={va_loss:.6f} -> saved best")
        else:
            no_improve += 1
            print(f"epoch={ep+1}/{epochs} train_loss={tr_loss:.6f} val_loss={va_loss:.6f} (no improvement {no_improve}/{patience})")
            if no_improve >= patience:
                print(f"Early stopping at epoch {ep+1}. Best val_loss={best_val:.6f}")
                break

    # 确保模型已保存
    if not os.path.exists(MODEL_PATH):
        torch.save({
            'state_dict': model.state_dict(),
            'look_back': look_back,
            'n_features': Xtr.shape[2],
            'prediction_steps': pred_len,
            'target_column': target_col,
            'feature_columns': feats
        }, MODEL_PATH)
        print(f"Saved final model to {MODEL_PATH}")

    print(f"Training completed! Best validation loss: {best_val:.6f}")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Scaler saved to: {SCALER_PATH}")

if __name__ == '__main__':
    run()
