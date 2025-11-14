import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import warnings
import math

warnings.filterwarnings('ignore')

# ----------------
# Config
# ----------------
DATA_PATH = '../Data_Preprocess/clean_data.csv'
SAVE_DIR = './artifacts_patchtst'
MODEL_PATH = os.path.join(SAVE_DIR, 'model.pt')
SCALER_PATH = os.path.join(SAVE_DIR, 'scaler.json')

timestamp_col = 'Date'
target_col = 'USGG10YR Index'

# PatchTST specific parameters
look_back = 90
pred_len = 7
patch_len = 10      # 10天为一个patch
stride = 5          # 5天步长
d_model = 128
n_heads = 8
n_layers = 4        # 增加层数捕捉长期依赖
d_ff = 256
dropout = 0.1

# Training parameters
batch_size = 32
epochs = 100
lr = 1e-4
seed = 114514

# Early stopping
patience = 15
min_delta = 0.0

# ----------------
# Model Components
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
# Data Processing
# ----------------
class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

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
    X_list, y_list = [], []
    f = df[feat_cols].to_numpy(dtype=np.float32)
    y = df[target_col].to_numpy(dtype=np.float32)
    
    for t in range(look_back, len(df) - pred_len + 1):
        X_list.append(f[t - look_back:t])           # (90, F)
        y_list.append(y[t:t + pred_len])            # (7,)
    
    X = np.stack(X_list, axis=0)
    Y = np.stack(y_list, axis=0)
    
    print(f"Built {len(X)} windows: X{X.shape}, Y{Y.shape}")
    return X, Y

# ----------------
# Training
# ----------------
def train_model(model, train_loader, val_loader, epochs, lr, model_path, device):
    """训练PatchTST模型"""
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.MSELoss()
    
    best_val_loss = float('inf')
    no_improve = 0
    
    print(f"\nStarting training for {epochs} epochs...")
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_count = 0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * batch_x.size(0)
            train_count += batch_x.size(0)
        
        train_loss = train_loss / train_count
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_count = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                
                val_loss += loss.item() * batch_x.size(0)
                val_count += batch_x.size(0)
        
        val_loss = val_loss / val_count
        
        # Early stopping
        improved = val_loss + min_delta < best_val_loss
        if improved:
            best_val_loss = val_loss
            no_improve = 0
            torch.save({
                'state_dict': model.state_dict(),
                'seq_len': look_back,
                'pred_len': pred_len,
                'n_features': model.n_features,
                'patch_len': patch_len,
                'stride': stride,
                'd_model': d_model,
                'n_heads': n_heads,
                'n_layers': n_layers,
                'd_ff': d_ff,
                'dropout': dropout,
                'target_column': target_col,
            }, model_path)
            print(f"epoch={epoch+1}/{epochs} train_loss={train_loss:.6f} val_loss={val_loss:.6f} -> saved best")
        else:
            no_improve += 1
            print(f"epoch={epoch+1}/{epochs} train_loss={train_loss:.6f} val_loss={val_loss:.6f} (no improvement {no_improve}/{patience})")
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}. Best val_loss={best_val_loss:.6f}")
                break
    
    return best_val_loss

def run():
    set_seed(seed)
    build_dirs()
    device = device_select()
    print(f"Using device: {device}")

    df = load_data(DATA_PATH)
    df_tr, df_va = split_by_dates(df)
    feats = feature_cols(df)

    Xtr, Ytr = build_windows(df_tr, feats)
    Xva, Yva = build_windows(df_va, feats)

    # 标准化特征
    mean, std = standardize_fit(Xtr)
    Xtr = standardize_apply(Xtr, mean, std)
    Xva = standardize_apply(Xva, mean, std)

    # 保存标准化参数
    scaler = {'mean': mean.tolist(), 'std': std.tolist(), 'feat_cols': feats}
    with open(SCALER_PATH, 'w') as f:
        json.dump(scaler, f)

    # 创建数据集和数据加载器
    train_dataset = TimeSeriesDataset(Xtr, Ytr)
    val_dataset = TimeSeriesDataset(Xva, Yva)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    # 初始化模型
    model = PatchTST(
        seq_len=look_back,
        pred_len=pred_len,
        n_features=Xtr.shape[2],
        patch_len=patch_len,
        stride=stride,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        dropout=dropout
    ).to(device)
    
    print(f"Model initialized with {sum(p.numel() for p in model.parameters()):,} parameters")
    print(f"Patch configuration: patch_len={patch_len}, stride={stride}")
    print(f"Number of patches: {(look_back - patch_len) // stride + 1}")

    # 训练模型
    best_val_loss = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        lr=lr,
        model_path=MODEL_PATH,
        device=device
    )

    print(f"Training completed! Best validation loss: {best_val_loss:.6f}")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Scaler saved to: {SCALER_PATH}")

if __name__ == '__main__':
    run()
