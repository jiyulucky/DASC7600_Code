# treasury_train_eval.py
import numpy as np
import pandas as pd
from pathlib import Path

from chronosx.chronosx import ChronosXPipeline
from chronosx.utils import ChronosDataset
from gluonts.dataset.split import split
from gluonts.ev.metrics import MASE, MeanWeightedSumQuantileLoss
from gluonts.model.evaluation import evaluate_forecasts

import matplotlib.pyplot as plt


# -------------------------------------------------------------------
# Config
# -------------------------------------------------------------------
data_path = Path("../Data_Preprocess/clean_data.csv")
out_dir = Path("./output/finetune_treasury_base")
out_dir.mkdir(parents=True, exist_ok=True)

target_col = "USGG10YR Index"       # US Treasury 10Y yield
time_col = "Date"
cov_prefix = ""                     # no prefix for treasury features

prediction_length = 7               # 7 days horizon
lookback_days = 90                  # 90 days context
step_days = 1                       # sliding step

# splits (same as other models)
train_end = pd.Timestamp("2017-11-14")
val_start = pd.Timestamp("2017-11-15")
val_end = pd.Timestamp("2021-09-06")
test_start = pd.Timestamp("2021-09-07")
test_end = pd.Timestamp("2023-08-01")


# -------------------------------------------------------------------
# Load and basic checks
# -------------------------------------------------------------------
print("Loading treasury dataset ...")
df = pd.read_csv(data_path)
df[time_col] = pd.to_datetime(df[time_col])
df = df.sort_values(time_col).reset_index(drop=True)

print("Columns:")
print(df.columns.tolist())
print("Head:")
print(df.head())

ts = df[time_col].to_numpy()
# Select key features for treasury prediction
feature_cols = ['USGG2YR Index', 'USGG5YR Index', 'USGG30YR Index', 'SPX Index', 'VIX Index']
available_features = [col for col in feature_cols if col in df.columns]
cov_full = (
    df[available_features].to_numpy(dtype=np.float32).T
    if len(available_features) > 0
    else np.zeros((0, len(df)), dtype=np.float32)
)

# Full series entry (for rolling window generation)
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

# -------------------------------------------------------------------
# Validation slice -> entry_val -> ChronosDataset(mode="validation")
# -------------------------------------------------------------------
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
# Helpers
# -------------------------------------------------------------------
def idx_at(tarr, tstamp):
    """Return the left index where timestamp tstamp would be inserted."""
    return int(np.searchsorted(tarr, np.datetime64(tstamp), side="left"))


# Compute validation/test window counts so each 7d horizon fits
val_start_idx = idx_at(ts, val_start)
val_end_eff = val_end - pd.Timedelta(days=prediction_length - 1)
val_end_idx = idx_at(ts, val_end_eff)
windows_val = max(0, val_end_idx - val_start_idx + 1)

test_start_idx = idx_at(ts, test_start)
test_end_eff = test_end - pd.Timedelta(days=prediction_length - 1)
test_end_idx = idx_at(ts, test_end_eff)
windows_test = max(0, test_end_idx - test_start_idx + 1)

print(f"Validation windows: {windows_val} (start={val_start}, end_eff={val_end_eff})")
print(f"Test windows: {windows_test} (start={test_start}, end_eff={test_end_eff})")


# -------------------------------------------------------------------
# Build rolling-instance templates and materialize INPUT iterators
# -------------------------------------------------------------------
_, val_template = split([entry_full], offset=val_start_idx)
_, test_template = split([entry_full], offset=test_start_idx)

val_data = val_template.generate_instances(prediction_length, distance=step_days)
test_data = test_template.generate_instances(prediction_length, distance=step_days)

# IMPORTANT: Only materialize .input for forecasting.
# Keep .label unused so evaluate_forecasts() can consume it as expected.
val_inputs  = list(val_data.input)
test_inputs = list(test_data.input)

print(f"Materialized val_inputs={len(val_inputs)}, test_inputs={len(test_inputs)}")


# -------------------------------------------------------------------
# Init and finetune ChronosX adapters
# -------------------------------------------------------------------
num_covariates = entry_train["feat_dynamic_real"].shape[0]
print(f"num_covariates: {num_covariates}")

pipeline = ChronosXPipeline(
    pretrained_model_name_or_path="amazon/chronos-t5-base",
    prediction_length=prediction_length,
    num_covariates=num_covariates,
)

import math
# --- choose the context actually used by the InstanceSplitter ---
context_length = lookback_days   # 90
pred_len = prediction_length     # 7

# IMPORTANT: make the dataset use the same context_length
train_quantized = ChronosDataset(
    datasets=[[entry_train]],
    probabilities=[1.0],
    tokenizer=pipeline.tokenizer,
    context_length=context_length,      # <-- add this
    prediction_length=pred_len,
    mode="training",
).shuffle()

# --- compute theoretical number of training windows from raw data ---
T = len(entry_train["target"])
N = max(0, T - (context_length + pred_len) + 1)
print(f"[INFO] training windows (theoretical) = {N}")

# --- map that to steps/epochs just like you were doing ---
per_device_train_batch_size = 1
gradient_accumulation_steps = 8
desired_epochs = 5

effective_batch = per_device_train_batch_size * gradient_accumulation_steps
steps_per_epoch = math.ceil(N / max(1, effective_batch))
computed_max_steps = desired_epochs * steps_per_epoch
print(f"[INFO] steps_per_epoch ≈ {steps_per_epoch}, max_steps = {computed_max_steps}")


print("Preparing quantized validation dataset ...")
val_quantized = ChronosDataset(
    datasets=[[entry_val]],
    probabilities=[1.0],
    tokenizer=pipeline.tokenizer,
    prediction_length=prediction_length,
    mode="validation",
)

print("Finetuning adapters ...")
_, save_model_path = pipeline.finetune(
    out_dir,
    train_quantized,
    quantized_val_dataset=val_quantized,   # 传入验证集
    max_steps=computed_max_steps,
    skip_pretrained_validation=False,      # 先评零样本，再训再评
)



print("Reloading finetuned checkpoint ...")
pipeline = ChronosXPipeline(
    prediction_length=prediction_length,
    num_covariates=num_covariates,
    pretrained_model_name_or_path=out_dir / "final-checkpoint",
)


# -------------------------------------------------------------------
# Evaluate on validation and test
# -------------------------------------------------------------------
print("Evaluating on validation ...")
pipeline.chronosx.eval()
val_forecasts = pipeline.generate_forecasts(val_inputs)

# NOTE: pass val_data (object with .label) — NOT a tuple — to evaluate_forecasts
val_metrics = (
    evaluate_forecasts(
        val_forecasts,
        test_data=val_data,
        metrics=[
            MASE(),
            MeanWeightedSumQuantileLoss(np.arange(0.05, 1.00, 0.05).round(2).tolist()),
        ],
    )
    .reset_index(drop=True)
    .to_dict(orient="records")
)
print("Validation metrics:")
print(val_metrics)

print("Evaluating on test ...")
test_forecasts = pipeline.generate_forecasts(test_inputs)
test_metrics = (
    evaluate_forecasts(
        test_forecasts,
        test_data=test_data,  # keep original object so .label works
        metrics=[
            MASE(),
            MeanWeightedSumQuantileLoss(np.arange(0.05, 1.00, 0.05).round(2).tolist()),
        ],
    )
    .reset_index(drop=True)
    .to_dict(orient="records")
)
print("Test metrics:")
print(test_metrics)

pd.DataFrame(val_metrics).to_csv(out_dir / "metrics_val.csv", index=False)
pd.DataFrame(test_metrics).to_csv(out_dir / "metrics_test.csv", index=False)
print(f"Saved metrics to {out_dir}")


# -------------------------------------------------------------------
# Daily visualization on test (one PNG per test day)
# -------------------------------------------------------------------
print("Building daily test windows for visualization ...")

day_distance = 24

# compute how many daily windows we can make safely
test_start_idx = idx_at(ts, test_start)
test_end_eff = test_end - pd.Timedelta(hours=prediction_length - 1)
test_end_eff_idx = idx_at(ts, test_end_eff)
windows_daily = max(0, (test_end_eff_idx - test_start_idx) // day_distance + 1)

# build daily windows with explicit windows count
_, test_template_daily = split([entry_full], offset=test_start_idx)
test_data_daily = test_template_daily.generate_instances(
    prediction_length, windows=windows_daily, distance=day_distance
)

# materialize before forecasting
inputs_daily = list(test_data_daily.input)
labels_daily = list(test_data_daily.label)

print(f"[INFO] Daily windows: {windows_daily}")
print("Generating daily forecasts ...")
daily_forecasts = pipeline.generate_forecasts(inputs_daily)


print("Preparing evaluation output dir ...")
eval_dir = out_dir / "evaluation"
eval_dir.mkdir(parents=True, exist_ok=True)


def extract_future_target(label_obj):
    """
    Robustly extract the 24h ground-truth target from the label payload.
    Depending on GluonTS version / splitter, the label may be:
      - a numpy array/list (the future target directly), or
      - a dict with keys like 'future_target' or 'target'.
    """
    if isinstance(label_obj, (np.ndarray, list, tuple)):
        return np.array(label_obj, dtype=float)
    if isinstance(label_obj, dict):
        if "future_target" in label_obj:
            return np.array(label_obj["future_target"], dtype=float)
        if "target" in label_obj:
            return np.array(label_obj["target"], dtype=float)
    raise ValueError(f"Unrecognized label format: {type(label_obj)} -> {label_obj}")


def extract_point_forecast(fcast_obj, expected_len=prediction_length):
    """
    Extract a 1D point forecast array of length = prediction_length.

    Supports:
      - numpy/list/tuple (already 1D horizon values)
      - dicts with keys '0.5', 'mean', or 'samples'
      - GluonTS Forecast objects (QuantileForecast, SampleForecast, etc.)
        via .quantile(0.5), .mean, or .samples
      - objects exposing .forecast_array
    """
    # 1) Already an array-like
    if isinstance(fcast_obj, (np.ndarray, list, tuple)):
        arr = np.array(fcast_obj, dtype=float)

    # 2) Dict from a serialized forecast
    elif isinstance(fcast_obj, dict):
        if "0.5" in fcast_obj:
            arr = np.array(fcast_obj["0.5"], dtype=float)
        elif "mean" in fcast_obj:
            arr = np.array(fcast_obj["mean"], dtype=float)
        elif "samples" in fcast_obj and len(fcast_obj["samples"]) > 0:
            arr = np.array(fcast_obj["samples"], dtype=float).mean(axis=0)
        else:
            raise ValueError("Dict forecast missing '0.5'/'mean'/'samples'.")

    else:
        # 3) GluonTS Forecast-like objects
        arr = None
        if hasattr(fcast_obj, "quantile"):
            try:
                arr = np.array(fcast_obj.quantile(0.5), dtype=float)
            except Exception:
                arr = None

        if arr is None and hasattr(fcast_obj, "mean"):
            try:
                arr = np.array(fcast_obj.mean, dtype=float)
            except Exception:
                arr = None

        if arr is None and hasattr(fcast_obj, "samples"):
            samples = getattr(fcast_obj, "samples", None)
            if samples is not None and len(samples) > 0:
                arr = np.array(samples, dtype=float).mean(axis=0)

        if arr is None and hasattr(fcast_obj, "forecast_array"):
            arr = np.array(fcast_obj.forecast_array, dtype=float)

        if arr is None:
            raise ValueError(
                "Forecast object does not expose quantile(0.5), mean, samples, or forecast_array."
            )

    # Ensure correct length; if off by a bit, trim/pad cautiously
    if arr.ndim != 1:
        arr = np.ravel(arr)

    if len(arr) < expected_len:
        if len(arr) == 0:
            raise ValueError("Empty forecast array.")
        pad_val = float(arr[-1])
        arr = np.pad(arr, (0, expected_len - len(arr)), constant_values=pad_val)
    elif len(arr) > expected_len:
        arr = arr[:expected_len]

    return arr


print("Rendering daily figures ...")

# How many daily windows should exist in [test_start, test_end] (inclusive of start, end adjusted by horizon)
expected_daily = int(((test_end - pd.Timedelta(hours=prediction_length - 1)) - test_start) / pd.Timedelta(hours=24)) + 1
print(f"[INFO] Expected ~{expected_daily} daily windows; got {len(inputs_daily)} inputs.")

# If daily generator yielded too few, fallback to stride-24 sampling from the already materialized 1h inputs
use_fallback = len(inputs_daily) == 0 or len(inputs_daily) < expected_daily
if use_fallback:
    print("[WARN] Daily generator produced fewer windows than expected; falling back to 1h instances (stride=24).")
    inputs_1h = test_inputs  # already materialized
    # Materialize labels now (we didn't earlier, so .label is still intact)
    labels_1h = list(test_data.label)

    # Select the first instance of each day (every 24th instance)
    idxs = list(range(0, len(inputs_1h), 24))
    inputs_daily  = [inputs_1h[i] for i in idxs if i < len(inputs_1h)]
    labels_daily  = [labels_1h[i] for i in idxs if i < len(labels_1h)]
    daily_forecasts = pipeline.generate_forecasts(inputs_daily)
    print(f"[INFO] Fallback produced {len(inputs_daily)} daily windows.")

# Base index for naming: first test timestamp
test_start_idx = idx_at(ts, test_start)

# Iterate and plot (aligned filenames by i*24 hours after test_start)
for i, (inp, label, fcast) in enumerate(zip(inputs_daily, labels_daily, daily_forecasts)):
    start_idx = test_start_idx + i * 24
    if start_idx + prediction_length > len(ts):
        break
    pred_start_ts = pd.Timestamp(ts[start_idx])
    day_str = pred_start_ts.strftime("%Y-%m-%d")

    # Ground truth for the 24h horizon
    actual = extract_future_target(label)

    # Point forecast for the 24h horizon
    pred = extract_point_forecast(fcast, expected_len=prediction_length)

    # Safety check on lengths
    if len(actual) != prediction_length or len(pred) != prediction_length:
        print(f"[WARN] Skipping {day_str}: unexpected lengths actual={len(actual)}, pred={len(pred)}")
        continue

    # Metrics
    mse = float(np.mean((pred - actual) ** 2))
    mae = float(np.mean(np.abs(pred - actual)))

    # Plot
    plt.figure(figsize=(8, 4))
    plt.plot(range(prediction_length), actual, label="actual")
    plt.plot(range(prediction_length), pred, label="predict")
    plt.title(f"{day_str}  (MSE={mse:.6f}, MAE={mae:.6f})")
    plt.xlabel("horizon (hour)")
    plt.ylabel("dvol")
    plt.legend(loc="best")
    out_png = eval_dir / f"{day_str}.png"
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

print(f"Saved daily figures to {eval_dir}")

from scipy.stats import spearmanr

print("Computing aggregated metrics across all daily forecasts ...")

all_actual = []
all_pred = []

for label, fcast in zip(labels_daily, daily_forecasts):
    actual = extract_future_target(label)
    pred = extract_point_forecast(fcast, expected_len=prediction_length)
    if len(actual) != prediction_length or len(pred) != prediction_length:
        continue
    all_actual.append(actual)
    all_pred.append(pred)

actual_all = np.concatenate(all_actual) * 100.0
pred_all   = np.concatenate(all_pred) * 100.0

# metrics
corr = np.corrcoef(actual_all, pred_all)[0,1]
mse  = np.mean((pred_all - actual_all) ** 2)
mae  = np.mean(np.abs(pred_all - actual_all))
mape = np.mean(np.abs((pred_all - actual_all) / (actual_all + 1e-9))) * 100

act_diff = np.sign(np.diff(actual_all))
pred_diff= np.sign(np.diff(pred_all))
dir_acc  = np.mean(act_diff == pred_diff)

vol_ratio = np.std(pred_all) / (np.std(actual_all) + 1e-9)

# IC (Spearman rank corr)
ic, _ = spearmanr(actual_all, pred_all)

# (up=1/down=-1)
trend_acc = dir_acc

metrics_table = {
    "Corr": corr,
    "Dir_Acc": dir_acc,
    "Vol_Ratio": vol_ratio,
    "IC": ic,
    "Trend_Acc": trend_acc,
    "MSE": mse,
    "MAE": mae,
    "MAPE": mape,
}

print("Aggregated metrics:")
print(metrics_table)

# csv
pd.DataFrame([metrics_table]).to_csv(out_dir / "evaluation" / "metrics_daily_avg.csv", index=False)
print(f"Saved aggregated metrics to {out_dir/'evaluation'/'metrics_daily_avg.csv'}")
