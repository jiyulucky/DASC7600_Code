# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import joblib
import os
from tqdm import tqdm
import warnings
import math

# --- Import all shared helper functions from the evaluation file ---
from Evaluation import (
    DataProcessor,
    TimeSeriesDataset,
    train_patchtst_model,
    evaluate_model_and_create_visualizations
)

warnings.filterwarnings('ignore')

# --- PatchTST Model Components ---

class PatchEmbedding(nn.Module):
    """
    Patch embedding layer that converts time series into patches.
    """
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
    """
    Positional encoding for transformer.
    """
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
    """
    PatchTST model for time series forecasting.
    """
    def __init__(self, seq_len, pred_len, n_features, patch_len=16, stride=8, 
                 d_model=128, n_heads=8, n_layers=3, d_ff=256, dropout=0.1):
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

class PatchTSTWithChannelIndependence(nn.Module):
    """
    PatchTST model with channel independence - processes each feature separately.
    """
    def __init__(self, seq_len, pred_len, n_features, patch_len=16, stride=8, 
                 d_model=128, n_heads=8, n_layers=3, d_ff=256, dropout=0.1):
        super().__init__()
        
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_features = n_features
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model
        
        # Calculate number of patches
        self.num_patches = (seq_len - patch_len) // stride + 1
        
        # Patch embedding for univariate series
        self.patch_projection = nn.Linear(patch_len, d_model)
        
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
        
        # Output projection for each channel
        self.output_projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.num_patches * d_model, d_ff),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_ff, pred_len)
            ) for _ in range(n_features)
        ])
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(d_model)
        
        # Feature aggregation for final prediction (focusing on target feature)
        self.feature_aggregation = nn.Sequential(
            nn.Linear(n_features * pred_len, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, pred_len)
        )
        
    def forward(self, x):
        # x shape: [batch_size, seq_len, n_features]
        batch_size, seq_len, n_features = x.shape
        
        channel_outputs = []
        
        # Process each channel independently
        for channel_idx in range(n_features):
            # Extract single channel: [batch_size, seq_len]
            channel_data = x[:, :, channel_idx]
            
            # Create patches for this channel
            patches = []
            for i in range(self.num_patches):
                start_idx = i * self.stride
                end_idx = start_idx + self.patch_len
                patch = channel_data[:, start_idx:end_idx]  # [batch_size, patch_len]
                patches.append(patch)
            
            # Stack patches: [batch_size, num_patches, patch_len]
            patches = torch.stack(patches, dim=1)
            
            # Apply patch projection: [batch_size, num_patches, d_model]
            embedded_patches = self.patch_projection(patches)
            
            # Add positional encoding
            embedded_patches = self.pos_encoding(embedded_patches)
            
            # Apply layer normalization
            embedded_patches = self.layer_norm(embedded_patches)
            
            # Transformer encoder
            encoded = self.transformer_encoder(embedded_patches)  # [batch_size, num_patches, d_model]
            
            # Flatten and project to output for this channel
            flattened = encoded.reshape(batch_size, -1)  # [batch_size, num_patches * d_model]
            channel_output = self.output_projections[channel_idx](flattened)  # [batch_size, pred_len]
            
            channel_outputs.append(channel_output)
        
        # Stack all channel outputs: [batch_size, n_features, pred_len]
        all_outputs = torch.stack(channel_outputs, dim=1)
        
        # Reshape for aggregation: [batch_size, n_features * pred_len]
        all_outputs_flat = all_outputs.reshape(batch_size, -1)
        
        # Final aggregation to get single prediction
        final_output = self.feature_aggregation(all_outputs_flat)  # [batch_size, pred_len]
        
        return final_output

def create_patchtst_model(seq_len, pred_len, n_features, model_type='standard', **kwargs):
    """
    Factory function to create PatchTST models.
    
    Args:
        seq_len: Input sequence length
        pred_len: Prediction length
        n_features: Number of input features
        model_type: 'standard' or 'channel_independent'
        **kwargs: Additional model parameters
    """
    default_params = {
        'patch_len': 16,
        'stride': 8,
        'd_model': 128,
        'n_heads': 8,
        'n_layers': 3,
        'd_ff': 256,
        'dropout': 0.1
    }
    
    # Update with provided kwargs
    default_params.update(kwargs)
    
    if model_type == 'channel_independent':
        return PatchTSTWithChannelIndependence(
            seq_len=seq_len,
            pred_len=pred_len,
            n_features=n_features,
            **default_params
        )
    else:
        return PatchTST(
            seq_len=seq_len,
            pred_len=pred_len,
            n_features=n_features,
            **default_params
        )

# --- Main Execution Block ---
if __name__ == '__main__':
    # --- General Parameters ---
    LOOK_BACK = 168
    PREDICTION_STEPS = 24
    
    # --- PatchTST Model Parameters ---
    MODEL_TYPE = 'channel_independent'  # 'standard' or 'channel_independent'
    PATCH_LEN = 16
    STRIDE = 8
    D_MODEL = 128
    N_HEADS = 8
    N_LAYERS = 3
    D_FF = 256
    DROPOUT = 0.1
    
    # --- Training Parameters ---
    BATCH_SIZE = 64
    EPOCHS = 20
    LEARNING_RATE = 0.001
    
    # --- File Paths ---
    SCALER_PATH = 'scaler_patchtst.gz'
    MODEL_PATH = 'model_patchtst.pth'
    
    # --- Output Directory ---
    OUTPUT_DIR = "./images_patchtst_1"
    
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    # --- Device Setup ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # --- Load Data ---
    btc_df = pd.read_csv('../datasets/BTC_2024-07-15_to_2025-07-07.csv')
    eth_df = pd.read_csv('../datasets/ETH_2024-07-14_to_2025-07-07.csv')
    
    # =========================================================================
    #               PATCHTST MODEL PIPELINE (PyTorch)
    # =========================================================================
    print("\n\n" + "="*60 + "\n          PatchTST MODEL PIPELINE (PyTorch)\n" + "="*60)

    # Data splitting
    train_end_idx = int(len(btc_df) * 0.8)
    val_end_idx = int(len(btc_df) * 0.9)
    train_df = btc_df.iloc[:train_end_idx]
    val_df = btc_df.iloc[train_end_idx:val_end_idx]
    test_df_btc = btc_df.iloc[val_end_idx:]
    
    eth_val_end_idx = int(len(eth_df) * 0.9)
    test_df_eth = eth_df.iloc[eth_val_end_idx:]

    # Data processing
    processor_train = DataProcessor(train_df, LOOK_BACK, PREDICTION_STEPS)
    X_train, y_train, baseline_train = processor_train.process(mode='train')
    joblib.dump(processor_train.scaler, SCALER_PATH)
    
    processor_val = DataProcessor(val_df, LOOK_BACK, PREDICTION_STEPS)
    processor_val.scaler = joblib.load(SCALER_PATH)
    X_val, y_val, baseline_val = processor_val.process(mode='val')
    
    # Create datasets and dataloaders
    train_dataset = TimeSeriesDataset(X_train, y_train)
    val_dataset = TimeSeriesDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    N_FEATURES = X_train.shape[2]
    
    # Create model
    model = create_patchtst_model(
        seq_len=LOOK_BACK,
        pred_len=PREDICTION_STEPS,
        n_features=N_FEATURES,
        model_type=MODEL_TYPE,
        patch_len=PATCH_LEN,
        stride=STRIDE,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        d_ff=D_FF,
        dropout=DROPOUT
    ).to(device)
    
    print(f"\nModel Architecture: {MODEL_TYPE}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    print("\n--- Training the PatchTST Model ---")
    # Train the model
    train_patchtst_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        model_path=MODEL_PATH,
        device=device
    )

    print("\n--- Evaluating the trained PatchTST Model ---")
    # Load best model for evaluation
    eval_model = create_patchtst_model(
        seq_len=LOOK_BACK,
        pred_len=PREDICTION_STEPS,
        n_features=N_FEATURES,
        model_type=MODEL_TYPE,
        patch_len=PATCH_LEN,
        stride=STRIDE,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        d_ff=D_FF,
        dropout=DROPOUT
    ).to(device)
    
    eval_model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    
    # Create processor for evaluation
    eval_processor = DataProcessor(train_df, LOOK_BACK, PREDICTION_STEPS)
    eval_processor.scaler = joblib.load(SCALER_PATH)
    
    # Run evaluation with the new simplified function
    # Evaluate on BTC data
    evaluate_model_and_create_visualizations(
        model=eval_model,
        data_df=btc_df,
        processor=eval_processor,
        dataset_name="BTC",
        output_dir=OUTPUT_DIR,
        prediction_steps=PREDICTION_STEPS,
        device=device
    )
    
    # Evaluate on ETH data
    evaluate_model_and_create_visualizations(
        model=eval_model,
        data_df=eth_df,
        processor=eval_processor,
        dataset_name="ETH",
        output_dir=OUTPUT_DIR,
        prediction_steps=PREDICTION_STEPS,
        device=device
    )
    
    print(f"\n{'='*60}")
    print("PatchTST training and evaluation completed!")
    print(f"Results saved to: {OUTPUT_DIR}")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Scaler saved to: {SCALER_PATH}")
    print(f"{'='*60}")
