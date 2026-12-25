import io
import time
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from rf_backend import load_model_artifact, classify_training_format_samples
from hackrf_receiver import capture_iq_once, get_hackrf_status

st.set_page_config(page_title="NAIN | RF Detection", page_icon="📡", layout="wide")

st.title("📡 NAIN — RF Drone Detection Dashboard")
st.caption("RF-only prototype | HackRF One + Raspberry Pi 5 (planned)")

st.warning(
    "LIVE CLASSIFICATION IS NOT VALIDATED YET. The saved Random Forest was trained "
    "on real-valued DroneRF CSV samples, while HackRF produces complex I/Q samples. "
    "Live captures are shown as RF measurements only; they are not labelled as drone detections."
)

if "events" not in st.session_state:
    st.session_state.events = []
if "last_capture" not in st.session_state:
    st.session_state.last_capture = None

with st.sidebar:
    st.header("Receiver settings")
    frequency_mhz = st.number_input("Centre frequency (MHz)", min_value=1.0, max_value=6000.0, value=5800.0, step=1.0)
    sample_rate_msps = st.selectbox("Sample rate (MS/s)", [1.0, 2.0, 4.0, 8.0, 10.0], index=1)
    gain_db = st.slider("RX gain (dB)", min_value=0, max_value=40, value=20, step=1)
    duration_s = st.select_slider("Capture duration (seconds)", options=[0.25, 0.5, 1.0, 2.0], value=0.5)
    st.caption("Receive-only settings. No transmission or jamming functions are included.")

tab_live, tab_model, tab_events, tab_info = st.tabs(
    ["Live RF Monitor", "Existing Model Test", "Event History", "System & Setup"]
)

with tab_live:
    st.subheader("HackRF live receiver")
    status_col, detail_col = st.columns([1, 2])
    try:
        detected, status_text = get_hackrf_status()
    except Exception as exc:
        detected, status_text = False, f"Receiver check failed: {exc}"

    with status_col:
        st.metric("HackRF status", "Detected" if detected else "Not detected")
    with detail_col:
        st.info(status_text)

    st.write(
        "When the HackRF USB connection and RF input are healthy, use the capture button "
        "to collect a short I/Q block and view its spectrum."
    )
    if st.button("Capture RF sample", type="primary", disabled=not detected):
        with st.spinner("Capturing I/Q samples from HackRF..."):
            try:
                iq, metadata = capture_iq_once(
                    frequency_hz=frequency_mhz * 1e6,
                    sample_rate_hz=sample_rate_msps * 1e6,
                    gain_db=gain_db,
                    duration_s=duration_s,
                )
                st.session_state.last_capture = (iq, metadata)
                st.session_state.events.insert(0, {
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "event": "RF capture",
                    "details": f"{frequency_mhz:.3f} MHz, {len(iq):,} complex samples",
                    "result": "Captured"
                })
                st.success(f"Captured {len(iq):,} I/Q samples.")
            except Exception as exc:
                st.error(f"Capture failed: {exc}")

    if st.session_state.last_capture is not None:
        iq, meta = st.session_state.last_capture
        c1, c2, c3 = st.columns(3)
        c1.metric("Centre frequency", f"{meta['frequency_hz']/1e6:.3f} MHz")
        c2.metric("Sample rate", f"{meta['sample_rate_hz']/1e6:.2f} MS/s")
        c3.metric("Samples captured", f"{len(iq):,}")

        # Display a relative FFT spectrum. This is a receiver diagnostic, not a drone classifier.
        nfft = min(len(iq), 65536)
        segment = iq[:nfft]
        window = np.hanning(nfft)
        spectrum = np.fft.fftshift(np.fft.fft(segment * window))
        power_db = 20 * np.log10(np.maximum(np.abs(spectrum), 1e-12))
        offsets = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0/meta["sample_rate_hz"])) / 1e6
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(offsets, power_db, linewidth=0.7)
        ax.set_xlabel("Frequency offset (MHz)")
        ax.set_ylabel("Relative magnitude (dB)")
        ax.set_title("Captured IQ spectrum (relative scale)")
        ax.grid(True, alpha=0.25)
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)

        raw = io.BytesIO()
        np.save(raw, iq.astype(np.complex64))
        st.download_button(
            "Download captured I/Q (.npy)",
            data=raw.getvalue(),
            file_name=f"nain_iq_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npy",
            mime="application/octet-stream",
        )
        st.caption("Spectrum is a relative display. It is not calibrated power in dBm and does not identify a drone.")

with tab_model:
    st.subheader("Test the existing DroneRF-trained model")
    st.warning(
        "This test is for real-valued sample data in the same CSV-style format used by your notebook. "
        "It is not a live HackRF I/Q prediction and is not proof of real-world drone detection."
    )
    model_path = st.text_input("Model file path", value="drone_rf_classifier.joblib")
    uploaded = st.file_uploader("Upload a DroneRF-format CSV sample file", type=["csv", "txt"])
    if st.button("Load model details"):
        try:
            artifact = load_model_artifact(model_path)
            st.success("Model artifact loaded.")
            st.write("Feature order:", artifact["feature_columns"])
            st.write("Window size:", artifact["window_size"])
            st.write("Classes:", artifact["classes"])
        except Exception as exc:
            st.error(f"Could not load model: {exc}")

    if uploaded is not None and st.button("Run offline model test"):
        try:
            artifact = load_model_artifact(model_path)
            raw_bytes = uploaded.getvalue()
            samples = pd.read_csv(io.BytesIO(raw_bytes), header=None).to_numpy().astype(float).ravel()
            # Notebook's CSV format stores the signal as a comma-separated row.
            # If the file is one-column-per-sample, flattening still reads the values.
            results = classify_training_format_samples(samples, artifact)
            counts = pd.Series(results).value_counts().rename_axis("Predicted class").reset_index(name="Windows")
            st.write(f"Processed {len(results)} windows of {artifact['window_size']} samples.")
            st.dataframe(counts, use_container_width=True)
            st.caption("Predictions are valid only as a replay of the training-data representation; dataset bias remains.")
        except Exception as exc:
            st.error(f"Offline test failed: {exc}")

with tab_events:
    st.subheader("Session event history")
    if st.session_state.events:
        st.dataframe(pd.DataFrame(st.session_state.events), use_container_width=True)
        csv = pd.DataFrame(st.session_state.events).to_csv(index=False).encode("utf-8")
        st.download_button("Export event history CSV", csv, "nain_event_history.csv", "text/csv")
    else:
        st.info("No events recorded in this dashboard session yet.")

with tab_info:
    st.subheader("NAIN software architecture")
    st.markdown("""
    1. **HackRF capture:** SoapySDR receives complex I/Q samples.
    2. **RF monitor:** displays a relative spectrum and saves raw I/Q captures.
    3. **Existing classifier:** loads the Random Forest artifact and tests compatible real-valued DroneRF-format samples.
    4. **Validation bridge (next stage):** compare labelled HackRF recordings against the DroneRF feature distribution, then decide whether retraining is required.
    5. **Dashboard:** provides receiver status, capture controls, model replay and event history.
    """)
    st.error(
        "Do not interpret a spectrum peak or an offline model output as a confirmed drone. "
        "A validated HackRF training/validation dataset and a tested decision rule are still required."
    )
    st.markdown("**Hardware:** HackRF One over USB. Raspberry Pi 5 (8GB) is the planned deployment computer. "
                "The SMA antenna connector issue must be repaired before connecting the antenna for RF testing.")
