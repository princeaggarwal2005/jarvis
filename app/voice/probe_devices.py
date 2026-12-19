"""Probe MME and WASAPI audio devices for 16 kHz mono int16 support."""

import sounddevice as sd

TARGET_APIS = {"MME", "Windows WASAPI"}
SAMPLE_RATE, CHANNELS, DTYPE = 16_000, 1, "int16"


def check_stream(is_input: bool, device_idx: int) -> str:
    """Return 'OK' if device supports the target PCM format, else the PortAudio error."""
    check = sd.check_input_settings if is_input else sd.check_output_settings
    try:
        check(device=device_idx, samplerate=SAMPLE_RATE, channels=CHANNELS, dtype=DTYPE)
        return "OK"
    except sd.PortAudioError as exc:
        return f"FAIL ({exc})"


def main() -> None:
    host_apis = [api["name"] for api in sd.query_hostapis()]
    print(f"Default indices (in, out): {tuple(sd.default.device)} | Testing {SAMPLE_RATE} Hz, {CHANNELS} ch, {DTYPE}\n")
    for idx, dev in enumerate(sd.query_devices()):
        api_name = host_apis[dev["hostapi"]]
        if api_name not in TARGET_APIS:
            continue
        for label, is_input, cap_key in (("IN ", True, "max_input_channels"), ("OUT", False, "max_output_channels")):
            if dev[cap_key] > 0:
                status = check_stream(is_input, idx)
                rate = int(dev["default_samplerate"])
                print(f"[{idx:>2}] {label} | {api_name:<14} | {dev['name']} ({rate} Hz) -> {status}")


if __name__ == "__main__":
    main()
