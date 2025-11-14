import numpy as np
import pandas as pd
from pathlib import Path
import warnings
import math

from chronosx.chronosx import ChronosXPipeline
from chronosx.utils import ChronosDataset

warnings.filterwarnings('ignore')

# -------------------------------------------------------------------
# Config
# -------------------------------------------------------------------
DATA_PATH = "../Data_Preprocess/clean_data.csv"
OUT_DIR = Path("./output/finetune_treasury_base")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Target and time columns
target_col = "USGG10YR Index"
time_col = "Date"

# Model parameters
prediction_length = 7               # 7 days prediction
lookback_days = 90                  # 90 days context

# Training splits
train_end = pd.Timestamp("2017-11-14")
val_start = pd.Timestamp("2017-11-15")
val_end = pd.Timestamp("2021-09-06")

print("ChronosX Fine-tuning for US Treasury 10Y Yield Prediction")

# -------------------------------------------------------------------
# Load and preprocess data
# -------------------------------------------------------------------
print("Loading treasury dataset...")
df = pd.read_csv(DATA_PATH)
df[time_col] = pd.to_datetime(df[time_col])
df = df.sort_values(time_col).reset_index(drop=True)

print("Columns:")
print(df.columns.tolist())
print("Head:")
print(df.head())

# Select key features for treasury prediction
feature_cols = ['USGG2YR Index', 'USGG5YR Index', 'USGG30YR Index', 'SPX Index', 'VIX Index']
available_features = [col for col in feature_cols if col in df.columns]
cov_full = (
    df[available_features].to_numpy(dtype=np.float32).T
    if len(available_features) > 0
    else np.zeros((0, len(df)), dtype=np.float32)
)

# Full series entry
start_full = pd.Period(df[time_col].iloc[0], freq="D")
entry_full = {
    "start": start_full,
    "target": df[target_col].to_numpy(dtype=np.float32),
    "feat_dynamic_real": cov_full,
}

# Training series cropped to train_end
train_mask = df[time_col] <= train_end
df_train = df.loc[train_mask].reset_index(drop=True)
cov_train = (
    df_train[available_features].to_numpy(dtype=np.float32).T
    if len(available_features) > 0
    else np.zeros((0, len(df_train)), dtype=np.float32)
)
start_train = pd.Period(df_train[time_col].iloc[0], freq="D")
entry_train = {
    "start": start_train,
    "target": df_train[target_col].to_numpy(dtype=np.float32),
    "feat_dynamic_real": cov_train,
}

# Validation slice
val_hist_start = val_start - pd.Timedelta(days=lookback_days)
val_mask = (df[time_col] >= val_hist_start) & (df[time_col] <= val_end)
df_val = df.loc[val_mask].reset_index(drop=True)

cov_val = (
    df_val[available_features].to_numpy(dtype=np.float32).T
    if len(available_features) > 0
    else np.zeros((0, len(df_val)), dtype=np.float32)
)
start_val = pd.Period(df_val[time_col].iloc[0], freq="D")
entry_val = {
    "start": start_val,
    "target": df_val[target_col].to_numpy(dtype=np.float32),
    "feat_dynamic_real": cov_val,
}

# -------------------------------------------------------------------
# Initialize ChronosX and finetune
# -------------------------------------------------------------------
num_covariates = entry_train["feat_dynamic_real"].shape[0]
print(f"num_covariates: {num_covariates}")

pipeline = ChronosXPipeline(
    pretrained_model_name_or_path="amazon/chronos-t5-base",
    prediction_length=prediction_length,
    num_covariates=num_covariates,
)

context_length = lookback_days
pred_len = prediction_length

train_quantized = ChronosDataset(
    datasets=[[entry_train]],
    probabilities=[1.0],
    tokenizer=pipeline.tokenizer,
    context_length=context_length,
    prediction_length=pred_len,
    mode="training",
).shuffle()

T = len(entry_train["target"])
N = max(0, T - (context_length + pred_len) + 1)
print(f"Training windows: {N}")

per_device_train_batch_size = 1
gradient_accumulation_steps = 8
desired_epochs = 5

effective_batch = per_device_train_batch_size * gradient_accumulation_steps
steps_per_epoch = math.ceil(N / max(1, effective_batch))
computed_max_steps = desired_epochs * steps_per_epoch
print(f"Steps per epoch: {steps_per_epoch}, max_steps: {computed_max_steps}")

print("Preparing validation dataset...")
val_quantized = ChronosDataset(
    datasets=[[entry_val]],
    probabilities=[1.0],
    tokenizer=pipeline.tokenizer,
    prediction_length=prediction_length,
    mode="validation",
)

print("Finetuning adapters...")
_, save_model_path = pipeline.finetune(
    OUT_DIR,
    train_quantized,
    quantized_val_dataset=val_quantized,
    max_steps=computed_max_steps,
    skip_pretrained_validation=False,
)

print(f"Model saved to: {save_model_path}")
print("Training completed!")
