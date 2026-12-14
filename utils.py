
import numpy as np

def prepare_data(arr, seq_len, pred_len=1, cfg=None):
    """arr: (time, lat, lon, alt).

    cfg["fix_axes"] (ConvLSTM only, default False): transpose the cube to
    (alt, lat, lon) instead of reshaping it. The plain reshape below, used by
    every model trained before, scrambles the spatial axes when alt > 1 (with
    alt == 1 both are identical). Keep it False to reproduce/evaluate old models.
    X: (N, seq_len, alt, lat, lon, 1) and y: (N, alt, lat, lon, 1) with fix_axes.
    """
    cfg = cfg or {}
    if cfg.get("fix_axes") and cfg.get("architecture") != "DLinear":
        arr = np.transpose(arr, (0, 3, 1, 2))  # (time, alt, lat, lon): reshape below is now a no-op
    timestamps = arr.shape[0]
    data_points = 1 # e.g., 1 variable/feature
    if cfg.get("fix_axes") and cfg.get("architecture") != "DLinear":
        altitude, latitude, longitude = arr.shape[1], arr.shape[2], arr.shape[3]
    else:
        altitude = arr.shape[-1]
        latitude = arr.shape[1]
        longitude = arr.shape[2]

    arr = arr.reshape(timestamps, data_points, altitude, latitude, longitude)

    if cfg.get("architecture") == "DLinear":
        # Flatten spatial dims -> cada ponto espacial vira um feature
        features = data_points * altitude * latitude * longitude
        arr = arr.reshape(timestamps, features)  # (timestamps, features)

    X, y = [], []

    for i in range(timestamps - seq_len - pred_len + 1):
        seq_x = arr[i:i+seq_len]
        # seq_y = arr[i+seq_len:i+seq_len+pred_len]
        seq_y = arr[i+seq_len]

        if cfg.get("architecture") != "DLinear":
            seq_x = np.transpose(seq_x, (0, 2, 3, 4, 1))  # (seq_len, alt, lat, lon, channels)
            seq_y = np.transpose(seq_y, (1, 2, 3, 0))    # (alt, lat, lon, channels)
        
        X.append(seq_x)
        y.append(seq_y)

    X = np.array(X)
    y = np.array(y)

    return X, y

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)
