import numpy as np

def _import_soapy():
    try:
        import SoapySDR
        from SoapySDR import SOAPY_SDR_RX, SOAPY_SDR_CF32
        return SoapySDR, SOAPY_SDR_RX, SOAPY_SDR_CF32
    except Exception as exc:
        raise RuntimeError(
            "SoapySDR Python bindings are not installed. Install SoapySDR and the HackRF driver first."
        ) from exc

def get_hackrf_status():
    SoapySDR, _, _ = _import_soapy()
    devices = SoapySDR.Device.enumerate()
    for device in devices:
        driver = str(device.get("driver", "")).lower()
        hardware = str(device.get("hardware", "")).lower()
        if "hackrf" in driver or "hackrf" in hardware:
            return True, f"HackRF enumerated: {device}"
    return False, "No HackRF device found by SoapySDR. Check USB connection and driver."

def capture_iq_once(frequency_hz, sample_rate_hz, gain_db=20, duration_s=0.5):
    SoapySDR, RX, CF32 = _import_soapy()
    devices = SoapySDR.Device.enumerate()
    device_info = None
    for item in devices:
        if "hackrf" in str(item).lower():
            device_info = item
            break
    if device_info is None:
        raise RuntimeError("HackRF not found.")

    sdr = SoapySDR.Device(device_info)
    stream = None
    try:
        sdr.setSampleRate(RX, 0, float(sample_rate_hz))
        sdr.setFrequency(RX, 0, float(frequency_hz))
        try:
            sdr.setGain(RX, 0, float(gain_db))
        except Exception:
            pass

        stream = sdr.setupStream(RX, CF32, [0])
        sdr.activateStream(stream)
        total = int(sample_rate_hz * duration_s)
        buffer = np.empty(16384, dtype=np.complex64)
        chunks = []
        captured = 0
        while captured < total:
            result = sdr.readStream(stream, [buffer], len(buffer), timeoutUs=1000000)
            if result.ret > 0:
                n = min(result.ret, total - captured)
                chunks.append(buffer[:n].copy())
                captured += n
            elif result.ret < 0:
                raise RuntimeError(f"HackRF stream read error: {result.ret}")
        iq = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.complex64)
        return iq, {
            "frequency_hz": float(frequency_hz),
            "sample_rate_hz": float(sample_rate_hz),
            "gain_db": float(gain_db),
        }
    finally:
        if stream is not None:
            try:
                sdr.deactivateStream(stream)
            finally:
                sdr.closeStream(stream)
