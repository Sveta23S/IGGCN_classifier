
import argparse
import json
import os
import sys
import io
import contextlib
import warnings
import numpy as np
import torch
import torch.nn.functional as F
import mne
from mne import create_info, EpochsArray
import joblib

# Подавление предупреждений о версиях sklearn при загрузке моделей
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_BINARY_MODEL = os.path.abspath(
    os.path.join(ROOT_DIR, "dataset", "new_pipeline_improved",
                 "bin_model_results", "logreg_binary_model.joblib")
)
DEFAULT_TRAIN_FEATURES = os.path.abspath(
    os.path.join(ROOT_DIR, "dataset", "new_pipeline_improved",
                 "feature_matrix_train.npy")
)
DEFAULT_RAW_FEATURE_STATS_MEANS = os.path.abspath(
    os.path.join(ROOT_DIR, "dataset", "new_pipeline_improved",
                 "raw_feature_stats_means.npy")
)
DEFAULT_RAW_FEATURE_STATS_STDS = os.path.abspath(
    os.path.join(ROOT_DIR, "dataset", "new_pipeline_improved",
                 "raw_feature_stats_stds.npy")
)
def _find_latest_saved_model():
    out_dir = os.path.join(ROOT_DIR, "IGGCN", "IGGCN", "out", "tusz_eeg", "4_class", "GGNN")
    if not os.path.isdir(out_dir):
        return None
    candidates = []
    for entry in os.listdir(out_dir):
        params_path = os.path.join(out_dir, entry, "params.saved")
        if os.path.exists(params_path):
            candidates.append(params_path)
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


DEFAULT_SAVED = _find_latest_saved_model()
DEFAULT_GROUPED_MODEL = os.path.abspath(
    os.path.join(ROOT_DIR, "IGGCN", "IGGCN", "src_classical",
                 "grouped_classical", "mlp_grouped_baseline.joblib")
)
IGGCN_SRC = os.path.join(ROOT_DIR, "IGGCN", "IGGCN", "src")
PREPROCESS_SRC = os.path.join(ROOT_DIR, "IGGCN", "Preprocess", "new_pipeline")
SAMPLING_FREQ = 200.0
WINDOW_LENGTH_SECONDS = 12.0
WINDOW_STEP_SECONDS = 12.0
WAVE_TARGET_FS = 50.0
WAVE_MAX_POINTS = 10000
GROUPED_NAMES = ["mild", "danger"]
MULTICLASS_NAMES = ["cfsz", "gnsz", "absz", "ctsz"]
GROUPED_FROM_MULTICLASS = {
    "cfsz": "mild",
    "absz": "mild",
    "gnsz": "danger",
    "ctsz": "danger",
}
BASE_CHANNEL_NAMES = [
    "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "CZ", "PZ"
]

if IGGCN_SRC not in sys.path:
    sys.path.append(IGGCN_SRC)
if PREPROCESS_SRC not in sys.path:
    sys.path.append(PREPROCESS_SRC)

from eeg_TUSZ_19 import standardize_sensors, downsample, highpass, remove_line_noise  # noqa: E402
from core.model import Model  # noqa: E402


# Старые функции для GGNN модели удалены (не используются)


def load_binary_model(path):
    """
    Загружает бинарную модель. Поддерживает два формата:
    1. Старый формат: просто модель (для обратной совместимости)
    2. Новый формат: {"model": estimator, "threshold": float, ...}
    Возвращает словарь {"model": estimator, "threshold": float или None}
    """
    if path is None:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError(f"Binary model not found: {path}")
    obj = joblib.load(path)

    # Если это словарь с ключом "model" (новый формат)
    if isinstance(obj, dict) and "model" in obj:
        threshold = obj.get("threshold", None)
        return {"model": obj["model"], "threshold": threshold}

    # Старый формат - просто модель
    return {"model": obj, "threshold": None}


def load_grouped_model(path):
    if path is None:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError(f"Grouped model not found: {path}")
    obj = joblib.load(path)
    # saved as {"model": estimator}
    if isinstance(obj, dict) and "model" in obj:
        return obj["model"]
    return obj


def predict_grouped(model, feature_np, stats=None):
    feat_std = standardize_with_stats(feature_np, stats)
    x = feat_std.reshape(1, -1)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)[0, 1]
        pred = int(proba >= 0.5)
    else:
        pred = int(model.predict(x)[0])
        proba = None
    return pred, proba


_cached_feature_stats = None


def load_feature_stats(path=None, raw_stats_means_path=None, raw_stats_stds_path=None):
    """
    Load per-channel mean/std from training features.
    Предпочитает использовать статистики из СЫРЫХ данных (raw_feature_stats_*.npy),
    если они доступны. Иначе вычисляет из стандартизированных данных.
    """
    global _cached_feature_stats
    if _cached_feature_stats is not None:
        return _cached_feature_stats

    # Пытаемся загрузить статистики из сырых данных (предпочтительно)
    if raw_stats_means_path and raw_stats_stds_path:
        if os.path.exists(raw_stats_means_path) and os.path.exists(raw_stats_stds_path):
            try:
                channel_means = np.load(raw_stats_means_path)
                channel_stds = np.load(raw_stats_stds_path)
                _cached_feature_stats = (channel_means, channel_stds)
                print(
                    f"[INFO] Loaded RAW feature stats: channel_means shape={channel_means.shape}, channel_stds shape={channel_stds.shape}")
                print(
                    f"[INFO] Channel means range: [{channel_means.min():.4f}, {channel_means.max():.4f}]")
                print(
                    f"[INFO] Channel stds range: [{channel_stds.min():.4f}, {channel_stds.max():.4f}]")
                return _cached_feature_stats
            except Exception as e:
                print(f"[WARNING] Failed to load raw feature stats: {e}")

    # Fallback: вычисляем из стандартизированных данных
    if path is None or not os.path.exists(path):
        print(f"[WARNING] Feature stats file not found: {path}")
        print(
            "[WARNING] Binary model may not work correctly without proper feature standardization!")
        return None
    try:
        data = np.load(path, mmap_mode="r")
        # data shape: (N, channels, freqs)
        if len(data.shape) != 3:
            print(
                f"[WARNING] Unexpected feature matrix shape: {data.shape}, expected (N, channels, freqs)")
            return None
        # Вычисляем статистики так же, как в standardize_features:
        # для каждого канала - один mean и один std по всем образцам и частотам
        n_samples, n_channels, n_freqs = data.shape
        channel_means = np.zeros(n_channels)
        channel_stds = np.zeros(n_channels)

        for ch_idx in range(n_channels):
            # все образцы и частоты для этого канала
            channel_data = data[:, ch_idx, :]
            channel_means[ch_idx] = np.mean(channel_data)
            channel_std = np.std(channel_data)
            channel_stds[ch_idx] = channel_std if channel_std > 1e-8 else 1.0

        # Проверяем, стандартизированы ли данные
        # Если mean близок к 0 и std близок к 1, данные уже стандартизированы
        mean_abs = np.abs(channel_means).max()
        std_dev = np.abs(channel_stds - 1.0).max()

        if mean_abs < 0.1 and std_dev < 0.1:
            print(
                f"[WARNING] Feature stats suggest data is already standardized (mean≈0, std≈1)")
            print(
                f"[WARNING] These stats may not work correctly for raw EDF data!")
            print(
                f"[WARNING] Consider regenerating dataset to save raw feature statistics")

        _cached_feature_stats = (channel_means, channel_stds)
        print(
            f"[INFO] Loaded feature stats (from standardized data): channel_means shape={channel_means.shape}, channel_stds shape={channel_stds.shape}")
        print(
            f"[INFO] Channel means range: [{channel_means.min():.4f}, {channel_means.max():.4f}]")
        print(
            f"[INFO] Channel stds range: [{channel_stds.min():.4f}, {channel_stds.max():.4f}]")
        return _cached_feature_stats
    except Exception as e:
        print(f"[ERROR] Failed to load feature stats: {e}")
        return None


def standardize_with_stats(feat, stats):
    """
    Apply channel-wise standardization using precomputed stats.
    Стандартизация делается так же, как в standardize_features:
    для каждого канала применяется один mean и один std.
    """
    if stats is None:
        return feat
    channel_means, channel_stds = stats

    # Применяем стандартизацию для каждого канала
    feat_std = np.zeros_like(feat)
    for ch_idx in range(feat.shape[0]):
        feat_std[ch_idx, :] = (
            feat[ch_idx, :] - channel_means[ch_idx]) / channel_stds[ch_idx]

    return feat_std


def predict_binary(binary_model, feature_np, threshold=0.5):
    """
    feature_np: (channels, freq) -> flatten to 1D vector; returns (pred, prob) where pred uses threshold
    Модель должна быть Pipeline(StandardScaler(), LogisticRegression(...))
    """
    if binary_model is None:
        return None, None

    # Проверяем форму входных данных
    if feature_np.ndim != 2:
        raise ValueError(
            f"Expected 2D feature array (channels, freq), got shape {feature_np.shape}")

    # Flatten в 1D вектор: (channels, freq) -> (channels * freq,)
    x = feature_np.reshape(1, -1)

    # Проверяем размерность
    if hasattr(binary_model, "n_features_in_"):
        expected_features = binary_model.n_features_in_
        actual_features = x.shape[1]
        if expected_features != actual_features:
            raise ValueError(
                f"Feature dimension mismatch: model expects {expected_features} features, "
                f"got {actual_features} (shape {feature_np.shape} -> {x.shape[1]} features)"
            )

    prob = None
    if hasattr(binary_model, "predict_proba"):
        proba = binary_model.predict_proba(x)
        prob = float(proba[0, 1])
        pred = int(prob >= threshold)
    else:
        pred = int(binary_model.predict(x)[0])
    return pred, prob


def load_raw_preprocessed(edf_path):
    if not edf_path.lower().endswith('.edf'):
        raise ValueError(f"Выбранный файл не является EDF: {os.path.basename(edf_path)}")
    
    try:
        raw_data = mne.io.read_raw_edf(edf_path, verbose=False, preload=True)
    except Exception as e:
        raise RuntimeError(f"Ошибка при чтении EDF файла: {str(e)}")
        
    channel_config = os.path.basename(
        os.path.dirname(edf_path)) or "standard_19"
    raw_data = standardize_sensors(
        raw_data, channel_config, return_montage=False)
    if raw_data is None:
        raise RuntimeError("Не удалось стандартизировать сенсоры (несоответствие монтажа)")
    raw_data = highpass(raw_data, cutoff=1.0)
    raw_data = remove_line_noise(raw_data)
    raw_data, _ = downsample(raw_data, SAMPLING_FREQ)
    return raw_data


def compute_log_spectrum_features(window_data, sampling_freq, num_bins=100, fmin=1.0, fmax=40.0):
    n_samples = window_data.shape[-1]
    fft_values = np.fft.rfft(window_data, n=n_samples, axis=-1)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / float(sampling_freq))
    valid_mask = (freqs >= fmin) & (freqs <= fmax)
    spectral_slice = np.abs(fft_values[:, valid_mask])

    if spectral_slice.size == 0:
        return np.zeros((window_data.shape[0], num_bins), dtype=np.float32)

    spectral_slice[spectral_slice <= 0.0] = 1e-8
    log_amplitude = np.log(spectral_slice)
    split_indices = np.array_split(np.arange(log_amplitude.shape[1]), num_bins)
    features = np.zeros((window_data.shape[0], num_bins), dtype=np.float32)

    for bin_idx, freq_indices in enumerate(split_indices):
        if len(freq_indices) == 0:
            if bin_idx > 0:
                features[:, bin_idx] = features[:, bin_idx - 1]
            continue
        features[:, bin_idx] = log_amplitude[:, freq_indices].mean(axis=1)

    return features


def load_ggnn_model(path):
    if path is None:
        return None

    model_path = os.path.abspath(path)
    saved_dir = os.path.dirname(model_path) if os.path.isfile(model_path) else model_path
    params_path = model_path if os.path.isfile(model_path) else os.path.join(saved_dir, "params.saved")
    if not os.path.exists(params_path):
        raise FileNotFoundError(f"GGNN saved model not found: {params_path}")

    saved_params = torch.load(params_path, map_location="cpu")
    config = dict(saved_params.get("config", {}))
    config["pretrained"] = saved_dir
    config["no_cuda"] = True
    config["device"] = "cpu"

    model = Model(config)
    model.network = model.network.to("cpu")
    model.network.eval()

    stats_dir = os.path.abspath(config.get("data_dir", saved_dir))
    feature_means_path = os.path.join(stats_dir, "scaler_feature_means.npy")
    feature_stds_path = os.path.join(stats_dir, "scaler_feature_stds.npy")
    adj_mean_path = os.path.join(stats_dir, "scaler_adjacency_mean.npy")
    adj_std_path = os.path.join(stats_dir, "scaler_adjacency_std.npy")

    scaler_stats = None
    if all(os.path.exists(p) for p in [feature_means_path, feature_stds_path, adj_mean_path, adj_std_path]):
        scaler_stats = {
            "feature_means": np.load(feature_means_path),
            "feature_stds": np.load(feature_stds_path),
            "adj_mean": np.load(adj_mean_path),
            "adj_std": np.load(adj_std_path),
        }

    return {
        "model": model,
        "network": model.network,
        "config": config,
        "scaler_stats": scaler_stats,
    }


def standardize_ggnn_inputs(feature_np, adjacency_np, scaler_stats):
    if scaler_stats is None:
        return feature_np.astype(np.float32), adjacency_np.astype(np.float32)

    feature_means = scaler_stats["feature_means"]
    feature_stds = np.maximum(scaler_stats["feature_stds"], 1e-8)
    adj_mean = scaler_stats["adj_mean"]
    adj_std = np.maximum(scaler_stats["adj_std"], 1e-8)

    feature_scaled = np.zeros_like(feature_np, dtype=np.float32)
    for ch_idx in range(feature_np.shape[0]):
        feature_scaled[ch_idx, :] = (
            feature_np[ch_idx, :] - feature_means[ch_idx]) / feature_stds[ch_idx]

    adjacency_scaled = ((adjacency_np - adj_mean) / adj_std).astype(np.float32)
    return feature_scaled, adjacency_scaled


def predict_multiclass_ggnn(bundle, feature_np, adjacency_np):
    network = bundle["network"]
    config = bundle["config"]
    feature_np, adjacency_np = standardize_ggnn_inputs(
        feature_np, adjacency_np, bundle["scaler_stats"])

    context = torch.from_numpy(feature_np).float().unsqueeze(0)
    adj = torch.from_numpy(adjacency_np).float().unsqueeze(0)
    context_lens = torch.LongTensor([config["channel"]])

    with torch.no_grad():
        raw_context_vec, context_vec, init_adj = network.reshape(
            context, context_lens, adj)
        raw_node_vec = raw_context_vec
        init_node_vec = context_vec
        node_mask = None

        if config["graph_learn"]:
            cur_raw_adj, cur_adj = network.learn_graph(
                network.graph_learner,
                raw_node_vec,
                network.graph_skip_conn,
                node_mask=node_mask,
                graph_include_self=network.graph_include_self,
                init_adj=init_adj,
            )
        else:
            cur_raw_adj, cur_adj = None, init_adj

        if config["graph_module"] == "gcn":
            node_vec = torch.relu(network.encoder.graph_encoders[0](init_node_vec, cur_adj))
            for encoder in network.encoder.graph_encoders[1:-1]:
                node_vec = torch.relu(encoder(node_vec, cur_adj))
            node_vec = network.encoder.graph_encoders[-1](node_vec, cur_adj)
            output, channel_attention = network.compute_output(
                node_vec, node_mask=node_mask, return_attention=True)
        elif config["graph_module"] == "ggnn":
            node_vec = torch.relu(network.encoder(init_node_vec, cur_adj))
            output, channel_attention = network.compute_output(
                node_vec, node_mask=node_mask, return_attention=True)
        else:
            raise NotImplementedError(f"Unsupported graph module: {config['graph_module']}")

        if config["graph_learn"]:
            first_adj = cur_adj
            eps_adj = float(config.get("test_eps_adj", config.get("eps_adj", 0)))
            max_iter_ = int(config.get("max_iter", 0))
            for _ in range(max_iter_):
                pre_raw_adj = cur_raw_adj
                cur_raw_adj, cur_adj = network.learn_graph(
                    network.graph_learner2,
                    node_vec,
                    network.graph_skip_conn,
                    node_mask=node_mask,
                    graph_include_self=network.graph_include_self,
                    init_adj=init_adj,
                )
                update_adj_ratio = config.get("update_adj_ratio", None)
                if update_adj_ratio is not None:
                    cur_adj = update_adj_ratio * cur_adj + (1 - update_adj_ratio) * first_adj

                if config["graph_module"] == "ggnn":
                    node_vec = torch.relu(network.encoder(init_node_vec, cur_adj))
                else:
                    node_vec = network.encoder.graph_encoders[-1](node_vec, cur_adj)

                output, channel_attention = network.compute_output(
                    node_vec, node_mask=node_mask, return_attention=True)

                if pre_raw_adj is not None:
                    diff = torch.norm(cur_raw_adj - pre_raw_adj, p="fro").item()
                    if diff <= eps_adj:
                        break

        probs = F.softmax(output, dim=1).squeeze(0).cpu().numpy()
        pred_idx = int(np.argmax(probs))
        pred_label = MULTICLASS_NAMES[pred_idx]
        attention = channel_attention.squeeze(0).cpu().numpy() if channel_attention is not None else None

    grouped_label = GROUPED_FROM_MULTICLASS.get(pred_label)
    top_channels = None
    if attention is not None:
        order = np.argsort(attention)[::-1]
        top_channels = [
            {
                "channel": BASE_CHANNEL_NAMES[idx] if idx < len(BASE_CHANNEL_NAMES) else f"Ch{idx+1}",
                "index": int(idx),
                "score": float(attention[idx]),
            }
            for idx in order[: min(5, len(order))]
        ]

    return {
        "multiclass_pred": pred_idx,
        "multiclass_label": pred_label,
        "multiclass_probs": probs.tolist(),
        "binary_pred": 1,
        "binary_prob": None,
        "grouped_pred": None if grouped_label is None else int(grouped_label == "danger"),
        "grouped_label": grouped_label,
        "final_label": pred_label,
        "stage2_source": "ggnn",
        "channel_importance": attention.tolist() if attention is not None else None,
        "top_channels": top_channels,
    }


def waveform_preview(raw_data, start_sec=None, duration_sec=None, target_fs=WAVE_TARGET_FS, max_points=WAVE_MAX_POINTS):
    """Return waveform for each channel separately, downsampled for visualization."""
    orig_fs = raw_data.info["sfreq"]
    
    # Если указано конкретное окно, берем только его
    if start_sec is not None and duration_sec is not None:
        start_sample = int(start_sec * orig_fs)
        stop_sample = int((start_sec + duration_sec) * orig_fs)
        # Ограничиваем границы
        start_sample = max(0, min(start_sample, raw_data.n_times - 1))
        stop_sample = max(start_sample + 1, min(stop_sample, raw_data.n_times))
        data = raw_data.get_data(start=start_sample, stop=stop_sample)
    else:
        data = raw_data.get_data()  # shape: (n_channels, n_samples)

    # Calculate duration BEFORE any downsampling/resizing to preserve truth
    total_duration_sec = data.shape[1] / orig_fs

    decim = max(1, int(np.floor(orig_fs / target_fs)))
    
    # Даунсемплинг по времени
    # shape: (n_channels, n_samples_downsampled)
    data_downsampled = data[:, ::decim]

    # Ограничение количества точек для каждого канала
    n_samples = data_downsampled.shape[1]
    if n_samples > max_points:
        idx = np.linspace(0, n_samples - 1, num=max_points, dtype=int)
        data_downsampled = data_downsampled[:, idx]

    # Преобразуем в список списков: каждый канал отдельно
    channels_data = [data_downsampled[ch_idx, :].tolist()
                     for ch_idx in range(data_downsampled.shape[0])]

    fs_out = orig_fs / decim
    
    # Вычисляем общие min/max для всех каналов
    all_min = float(data_downsampled.min())
    all_max = float(data_downsampled.max())

    return {
        "fs": fs_out,
        # Теперь это массив массивов: [channel1_data, channel2_data, ...]
        "values": channels_data,
        "n_channels": int(data_downsampled.shape[0]),
        "channel_names": [str(ch) for ch in raw_data.ch_names[:data_downsampled.shape[0]]],
        "min": all_min,
        "max": all_max,
        "duration_sec": total_duration_sec,
    }


def preprocess_edf_window(edf_path, start_sec=0.0, duration_sec=WINDOW_LENGTH_SECONDS, raw_data=None):
    if raw_data is None:
        raw_data = load_raw_preprocessed(edf_path)

    start_sample = int(start_sec * SAMPLING_FREQ)
    stop_sample = int((start_sec + duration_sec) * SAMPLING_FREQ)
    if stop_sample > raw_data.n_times:
        stop_sample = raw_data.n_times
    if start_sample >= stop_sample:
        raise ValueError("Invalid window bounds")

    window_data = raw_data.get_data(start=start_sample, stop=stop_sample)
    if window_data.size == 0:
        raise ValueError("Empty window after slicing")

    # Features aligned with the newer training pipeline.
    log_amplitude = compute_log_spectrum_features(window_data, SAMPLING_FREQ)

    # Adjacency via coherence (same idea as new_pipeline)
    n_channels, n_samples = window_data.shape
    min_samples = max(50, int(SAMPLING_FREQ / 2))
    if n_samples < min_samples:
        adjacency_flat = np.zeros(19 * 19)
    else:
        max_channels = min(19, n_channels)
        adjacency_flat = np.zeros(19 * 19)
        try:
            from mne_connectivity import spectral_connectivity_epochs

            ch_names = raw_data.ch_names[:max_channels] if len(
                raw_data.ch_names) >= max_channels else [f"EEG{i+1}" for i in range(max_channels)]
            info = create_info(ch_names=ch_names,
                               sfreq=SAMPLING_FREQ, ch_types="eeg")
            epochs = EpochsArray(
                window_data[np.newaxis, :, :], info=info, verbose=False)

            for ch_idx in range(max_channels):
                spec_conn = spectral_connectivity_epochs(
                    data=epochs,
                    method="coh",
                    indices=([ch_idx] * max_channels, range(max_channels)),
                    sfreq=SAMPLING_FREQ,
                    fmin=1.0,
                    fmax=40.0,
                    faverage=True,
                    verbose=False,
                )
                spec_conn_value = spec_conn.get_data()
                if spec_conn_value.ndim > 1:
                    spec_conn_value = spec_conn_value.squeeze()
                if len(spec_conn_value) >= max_channels:
                    spec_conn_values = spec_conn_value[:max_channels]
                else:
                    spec_conn_values = np.zeros(max_channels)
                    spec_conn_values[: len(spec_conn_value)] = spec_conn_value.flatten()[
                        : len(spec_conn_value)]

                start_edge_idx = ch_idx * 19
                end_edge_idx = start_edge_idx + max_channels
                # zero-pad then fill
                adjacency_flat[start_edge_idx:end_edge_idx] = 0
                adjacency_flat[start_edge_idx: start_edge_idx +
                               len(spec_conn_values)] = spec_conn_values
        except Exception:
            adjacency_flat = np.zeros(19 * 19)

    return log_amplitude, adjacency_flat


def preprocess_edf_scan(edf_path, window_sec=WINDOW_LENGTH_SECONDS, step_sec=WINDOW_STEP_SECONDS, raw_data=None, start_sec=0.0, limit_end_sec=None):
    """Slice EDF into windows with given step. Returns list of (feat, adj, start_sec, end_sec) and raw_data."""
    if raw_data is None:
        raw_data = load_raw_preprocessed(edf_path)
    
    total_samples = raw_data.n_times
    total_duration_sec = total_samples / raw_data.info["sfreq"]

    # Check bounds
    if start_sec > total_duration_sec:
         raise ValueError(f"Начало интервала ({start_sec}с) превышает длительность файла ({total_duration_sec:.2f}с)")
    
    if limit_end_sec is not None and limit_end_sec > total_duration_sec:
         raise ValueError(f"Конец интервала ({limit_end_sec}с) превышает длительность файла ({total_duration_sec:.2f}с)")

    win_samples = int(window_sec * SAMPLING_FREQ)
    step_samples = int(step_sec * SAMPLING_FREQ)
    
    start_sample = int(start_sec * SAMPLING_FREQ)
    if limit_end_sec is not None:
        end_limit_sample = int(limit_end_sec * SAMPLING_FREQ)
    else:
        end_limit_sample = total_samples

    windows = []
    curr_start = start_sample
    while curr_start + win_samples <= end_limit_sample and curr_start + win_samples <= total_samples:
        stop_sample = curr_start + win_samples
        window_data = raw_data.get_data(start=curr_start, stop=stop_sample)
        if window_data.size > 0:
            window_start_sec = curr_start / SAMPLING_FREQ

            log_amplitude = compute_log_spectrum_features(
                window_data, SAMPLING_FREQ)

            # Adjacency via coherence
            n_channels, n_samples = window_data.shape
            min_samples = max(50, int(SAMPLING_FREQ / 2))
            max_channels = min(19, n_channels)
            adjacency_flat = np.zeros(19 * 19)
            if n_samples >= min_samples:
                try:
                    from mne_connectivity import spectral_connectivity_epochs

                    ch_names = raw_data.ch_names[:max_channels] if len(
                        raw_data.ch_names) >= max_channels else [f"EEG{i+1}" for i in range(max_channels)]
                    info = create_info(ch_names=ch_names,
                                       sfreq=SAMPLING_FREQ, ch_types="eeg")
                    epochs = EpochsArray(
                        window_data[np.newaxis, :max_channels, :], info=info, verbose=False)

                    for ch_idx in range(max_channels):
                        spec_conn = spectral_connectivity_epochs(
                            data=epochs,
                            method="coh",
                            indices=([ch_idx] * max_channels,
                                     range(max_channels)),
                            sfreq=SAMPLING_FREQ,
                            fmin=1.0,
                            fmax=40.0,
                            faverage=True,
                            verbose=False,
                        )
                        spec_conn_value = spec_conn.get_data()
                        if spec_conn_value.ndim > 1:
                            spec_conn_value = spec_conn_value.squeeze()
                        if len(spec_conn_value) >= max_channels:
                            spec_conn_values = spec_conn_value[:max_channels]
                        else:
                            spec_conn_values = np.zeros(max_channels)
                            spec_conn_values[: len(spec_conn_value)] = spec_conn_value.flatten()[
                                : len(spec_conn_value)]

                        start_edge_idx = ch_idx * 19
                        end_edge_idx = start_edge_idx + max_channels
                        adjacency_flat[start_edge_idx:end_edge_idx] = 0
                        adjacency_flat[start_edge_idx: start_edge_idx +
                                       len(spec_conn_values)] = spec_conn_values
                except Exception:
                    adjacency_flat = np.zeros(19 * 19)

            windows.append((log_amplitude, adjacency_flat,
                           window_start_sec, window_start_sec + window_sec))
        curr_start += step_samples

    return windows, raw_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--feature", help="Path to feature .npy (optional, otherwise use config split file)")
    parser.add_argument(
        "--adj", help="Path to adjacency .npy (optional, otherwise use config split file)")
    parser.add_argument("--label", help="Path to labels .npy (optional)")
    parser.add_argument("--data-dir", help="Override data_dir from config")
    parser.add_argument("--split", default="test", choices=[
                        "train", "dev", "test"], help="Which split to read when paths are omitted")
    parser.add_argument("--idx", type=int, default=0,
                        help="Index of sample inside npy arrays")
    parser.add_argument(
        "--edf", help="Path to raw EDF file to preprocess and infer")
    parser.add_argument("--start-sec", type=float, default=0.0,
                        help="Start time (seconds) for EDF window (single-window mode)")
    parser.add_argument("--duration-sec", type=float,
                        default=WINDOW_LENGTH_SECONDS, help="Duration (seconds) for EDF window")
    parser.add_argument("--scan-edf", action="store_true",
                        help="Scan entire EDF with sliding windows (uses duration as window length)")
    parser.add_argument("--window-step-sec", type=float,
                        default=WINDOW_STEP_SECONDS, help="Step between EDF windows in scan mode")
    parser.add_argument("--limit-end-sec", type=float,
                        help="End time (seconds) to stop scanning in EDF")
    parser.add_argument("--saved-model", default=DEFAULT_SAVED,
                        help="Path to saved GGNN model directory or params.saved")
    parser.add_argument("--binary-model", default=DEFAULT_BINARY_MODEL,
                        help="Path to binary seizure detector (joblib/pkl). If absent or missing, all windows run multi-class.")
    parser.add_argument("--binary-threshold", type=float, default=0.38,
                        help="Decision threshold for binary model (prob >= threshold => seizure)")
    parser.add_argument("--train-feature-stats", default=DEFAULT_TRAIN_FEATURES,
                        help="Path to feature_matrix_train.npy to compute channel-wise mean/std for binary detector preprocessing. If missing, raw features are used.")
    parser.add_argument("--raw-feature-stats-means", default=DEFAULT_RAW_FEATURE_STATS_MEANS,
                        help="Path to raw_feature_stats_means.npy (preferred over --train-feature-stats)")
    parser.add_argument("--raw-feature-stats-stds", default=DEFAULT_RAW_FEATURE_STATS_STDS,
                        help="Path to raw_feature_stats_stds.npy (preferred over --train-feature-stats)")
    parser.add_argument("--binary-debug", action="store_true",
                        help="Print debug info for binary detector (means/stds, raw prob)")
    parser.add_argument("--export-wave", action="store_true", default=True,
                        help="Export downsampled multi-channel waveform preview for visualization (включено по умолчанию)")
    parser.add_argument("--grouped-model", default=DEFAULT_GROUPED_MODEL,
                        help="Path to grouped mild/danger classifier (joblib)")
    args = parser.parse_args()

    result = {}
    log_buffer = io.StringIO()
    with contextlib.redirect_stdout(log_buffer):
        try:
            ggnn_bundle = load_ggnn_model(
                args.saved_model) if args.saved_model else None
            binary_model_obj = load_binary_model(
                args.binary_model) if args.binary_model else None
            grouped_model = load_grouped_model(
                args.grouped_model) if args.grouped_model else None

            feature_stats = load_feature_stats(
                path=args.train_feature_stats if args.train_feature_stats else None,
                raw_stats_means_path=args.raw_feature_stats_means if args.raw_feature_stats_means else None,
                raw_stats_stds_path=args.raw_feature_stats_stds if args.raw_feature_stats_stds else None
            )

            # Извлекаем модель и порог из binary_model_obj
            binary_model = binary_model_obj["model"] if binary_model_obj else None
            # Используем порог из модели, если он есть, иначе из аргументов
            binary_threshold = (binary_model_obj["threshold"]
                                if binary_model_obj and binary_model_obj["threshold"] is not None
                                else args.binary_threshold)

            # Проверяем тип модели
            if binary_model is not None:
                from sklearn.pipeline import Pipeline
                if isinstance(binary_model, Pipeline):
                    print(
                        f"[INFO] Binary model is a Pipeline with {len(binary_model.steps)} steps")
                    print(
                        f"[INFO] Pipeline steps: {[name for name, _ in binary_model.steps]}")
                else:
                    print(
                        f"[WARNING] Binary model is not a Pipeline, type: {type(binary_model)}")
                print(f"[INFO] Using binary threshold: {binary_threshold:.4f}")

            if args.edf:
                edf_path = os.path.abspath(args.edf)
                if args.scan_edf:
                    windows, raw_cached = preprocess_edf_scan(
                        edf_path,
                        window_sec=args.duration_sec,
                        step_sec=args.window_step_sec,
                        raw_data=None,
                        start_sec=args.start_sec,
                        limit_end_sec=args.limit_end_sec
                    )
                    window_results = []
                    seizure_count = 0
                    no_seizure_count = 0
                    grouped_counts = {"mild": 0, "danger": 0}
                    final_counts = {"no_seiz": 0, "cfsz": 0, "gnsz": 0, "absz": 0, "ctsz": 0}
                    for feat, adj, s, e in windows:
                        if feature_stats is not None:
                            feat_for_bin = standardize_with_stats(
                                feat, feature_stats)
                        else:
                            feat_for_bin = feat

                        if args.binary_debug and binary_model:
                            print(f"[DEBUG] window {s:.1f}-{e:.1f}")
                            print(
                                f"  feat shape: {feat.shape}, feat_for_bin shape: {feat_for_bin.shape}")
                            print(
                                f"  feat range: [{feat.min():.4f}, {feat.max():.4f}]")
                            print(
                                f"  feat_for_bin range: [{feat_for_bin.min():.4f}, {feat_for_bin.max():.4f}]")
                            print(
                                f"  feat_for_bin mean: {feat_for_bin.mean():.4f}, std: {feat_for_bin.std():.4f}")

                        bin_pred, bin_prob = (predict_binary(
                            binary_model, feat_for_bin, threshold=binary_threshold) if binary_model else (1, None))

                        if args.binary_debug and binary_model:
                            print(
                                f"  raw_bin_prob={bin_prob} threshold={binary_threshold:.4f} pred={bin_pred}")

                        infer_res = {
                            "binary_pred": bin_pred,
                            "binary_prob": bin_prob,
                            "grouped_pred": None,
                            "grouped_label": None,
                            "multiclass_pred": None,
                            "multiclass_label": None,
                            "final_label": "no_seiz",
                            "stage2_source": None,
                            "multiclass_probs": None,
                            "channel_importance": None,
                            "top_channels": None,
                        }
                        if bin_pred == 1:
                            seizure_count += 1
                            infer_res["final_label"] = "seizure"
                            if ggnn_bundle is not None:
                                second_stage_res = predict_multiclass_ggnn(
                                    ggnn_bundle, feat, adj)
                                infer_res.update(second_stage_res)
                                grouped_label = second_stage_res.get("grouped_label")
                                if grouped_label is not None:
                                    grouped_counts[grouped_label] = grouped_counts.get(
                                        grouped_label, 0) + 1
                            elif grouped_model is not None:
                                grouped_pred, grouped_prob = predict_grouped(
                                    grouped_model, feat, feature_stats)
                                if grouped_pred is not None and grouped_pred < len(GROUPED_NAMES):
                                    grouped_label = GROUPED_NAMES[grouped_pred]
                                    infer_res["grouped_pred"] = grouped_pred
                                    infer_res["grouped_label"] = grouped_label
                                    infer_res["final_label"] = grouped_label
                                    infer_res["stage2_source"] = "grouped"
                                    grouped_counts[grouped_label] = grouped_counts.get(
                                        grouped_label, 0) + 1
                        else:
                            no_seizure_count += 1
                        final_label = infer_res.get("final_label") or "no_seiz"
                        if final_label not in final_counts:
                            final_counts[final_label] = 0
                        final_counts[final_label] += 1
                        window_result = {
                            "start_sec": s,
                            "end_sec": e,
                        }
                        window_result.update(infer_res)
                        window_results.append(window_result)
                    
                    total_windows = len(window_results)
                    waveform = None
                    waveform_error = None
                    if args.export_wave:
                        try:
                            # Для режима "весь файл" (start_sec=0, limit_end_sec=None) 
                            # или для интервала - передаем параметры обрезки
                            duration_to_export = None
                            if args.limit_end_sec is not None:
                                duration_to_export = args.limit_end_sec - args.start_sec
                            
                            waveform = waveform_preview(
                                raw_cached,
                                start_sec=args.start_sec,
                                duration_sec=duration_to_export
                            )
                        except Exception as e:
                            waveform = None
                            waveform_error = str(e)
                    
                    result = {
                        "file_duration_sec": raw_cached.n_times / raw_cached.info["sfreq"],
                        "mode": "edf_scan",
                        "edf": edf_path,
                        "window_sec": args.duration_sec,
                        "step_sec": args.window_step_sec,
                        "ggnn_model_loaded": bool(ggnn_bundle),
                        "binary_model_loaded": bool(binary_model),
                        "binary_threshold": binary_threshold,
                        "grouped_model_loaded": bool(grouped_model),
                        "windows": window_results,
                        "summary": {
                            "total_windows": total_windows,
                            "binary_no_seizure": no_seizure_count,
                            "binary_seizure": seizure_count,
                            "grouped_counts": grouped_counts,
                            "final_counts": final_counts,
                        },
                        "waveform": waveform,
                        "waveform_error": waveform_error,
                    }
                else:
                    raw_cached = load_raw_preprocessed(edf_path)
                    feat, adj = preprocess_edf_window(
                        edf_path, start_sec=args.start_sec, duration_sec=args.duration_sec, raw_data=raw_cached)
                    if feature_stats is not None:
                        feat_for_bin = standardize_with_stats(
                            feat, feature_stats)
                    else:
                        feat_for_bin = feat

                    if args.binary_debug and binary_model:
                        print(
                            f"[DEBUG] window {args.start_sec}-{args.start_sec+args.duration_sec}")
                        print(
                            f"  feat shape: {feat.shape}, feat_for_bin shape: {feat_for_bin.shape}")
                        print(
                            f"  feat range: [{feat.min():.4f}, {feat.max():.4f}]")
                        print(
                            f"  feat_for_bin range: [{feat_for_bin.min():.4f}, {feat_for_bin.max():.4f}]")
                        print(
                            f"  feat_for_bin mean: {feat_for_bin.mean():.4f}, std: {feat_for_bin.std():.4f}")

                    bin_pred, bin_prob = (predict_binary(
                        binary_model, feat_for_bin, threshold=binary_threshold) if binary_model else (1, None))

                    if args.binary_debug and binary_model:
                        print(
                            f"  raw_bin_prob={bin_prob} threshold={binary_threshold:.4f} pred={bin_pred}")

                    infer_res = {
                        "binary_pred": bin_pred,
                        "binary_prob": bin_prob,
                        "grouped_pred": None,
                        "grouped_label": None,
                        "multiclass_pred": None,
                        "multiclass_label": None,
                        "final_label": "no_seiz",
                        "stage2_source": None,
                        "multiclass_probs": None,
                        "channel_importance": None,
                        "top_channels": None,
                    }
                    if bin_pred == 1:
                        infer_res["final_label"] = "seizure"
                        if ggnn_bundle is not None:
                            infer_res.update(
                                predict_multiclass_ggnn(ggnn_bundle, feat, adj))
                        elif grouped_model is not None:
                            grouped_pred, grouped_prob = predict_grouped(
                                grouped_model, feat, feature_stats)
                            if grouped_pred is not None and grouped_pred < len(GROUPED_NAMES):
                                infer_res["grouped_pred"] = grouped_pred
                                infer_res["grouped_label"] = GROUPED_NAMES[grouped_pred]
                                infer_res["final_label"] = GROUPED_NAMES[grouped_pred]
                                infer_res["stage2_source"] = "grouped"
                    result = {
                        "file_duration_sec": raw_cached.n_times / raw_cached.info["sfreq"],
                        "mode": "edf_single",
                        "edf": edf_path,
                        "start_sec": args.start_sec,
                        "duration_sec": args.duration_sec,
                        "ggnn_model_loaded": bool(ggnn_bundle),
                        "binary_model_loaded": bool(binary_model),
                        "binary_threshold": binary_threshold,
                        "grouped_model_loaded": bool(grouped_model),
                    }
                    result.update(infer_res)
                    if args.export_wave:
                        try:
                            result["waveform"] = waveform_preview(
                                raw_cached,
                                start_sec=args.start_sec,
                                duration_sec=args.duration_sec
                            )
                        except Exception as e:
                            result["waveform"] = None
                            result["waveform_error"] = str(e)
            else:
                result = {"error": "Путь к EDF файлу обязателен"}
        except Exception as e:
            result = {"error": str(e)}

    # Если произошла ошибка (например, неверный формат файла), логи могут быть лишними или пустыми
    if "error" in result:
        result["logs"] = ""
    else:
        result["logs"] = log_buffer.getvalue()

    # Ensure result is printed even if error occurred
    print(json.dumps(result))


if __name__ == "__main__":
    main()
