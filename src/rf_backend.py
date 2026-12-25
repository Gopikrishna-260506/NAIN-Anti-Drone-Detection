from pathlib import Path
import joblib
import numpy as np
import pandas as pd

def load_model_artifact(path="drone_rf_classifier.joblib"):
    artifact = joblib.load(Path(path))
    required = {"model", "feature_columns", "window_size", "classes"}
    if not isinstance(artifact, dict) or not required.issubset(artifact):
        raise ValueError("Model file does not have the expected NAIN artifact structure.")
    if len(artifact["feature_columns"]) != 6:
        raise ValueError("Expected six feature columns in the saved artifact.")
    return artifact

def extract_training_format_features(samples):
    """Exact six-feature calculation used in the notebook's DroneRF CSV training cells."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 1 or len(samples) == 0:
        raise ValueError("A non-empty one-dimensional real-valued window is required.")

    spectrum = np.abs(np.fft.rfft(samples))
    power_spectrum = spectrum ** 2
    total_power = np.sum(power_spectrum)

    frequencies = np.fft.rfftfreq(len(samples))
    spectral_centroid = (
        np.sum(frequencies * spectrum) / np.sum(spectrum)
        if np.sum(spectrum) > 0 else 0.0
    )

    if total_power > 0:
        probabilities = power_spectrum / total_power
        probabilities = probabilities[probabilities > 0]
        spectral_entropy = -np.sum(probabilities * np.log2(probabilities))
    else:
        spectral_entropy = 0.0

    return {
        "RMS": np.sqrt(np.mean(samples ** 2)),
        "Standard deviation": np.std(samples),
        "Peak amplitude": np.max(np.abs(samples)),
        "Average power": np.mean(samples ** 2),
        "Normalized spectral centroid": spectral_centroid,
        "Spectral entropy (bits)": spectral_entropy,
    }

def classify_training_format_samples(samples, artifact):
    """Replay real-valued training-format samples; intentionally not for complex HackRF IQ."""
    samples = np.asarray(samples, dtype=np.float64).ravel()
    window_size = int(artifact["window_size"])
    n_windows = len(samples) // window_size
    if n_windows == 0:
        raise ValueError(f"Need at least {window_size} real-valued samples.")
    windows = samples[:n_windows * window_size].reshape(n_windows, window_size)
    frame = pd.DataFrame([extract_training_format_features(w) for w in windows])
    frame = frame[artifact["feature_columns"]]
    return artifact["model"].predict(frame)
