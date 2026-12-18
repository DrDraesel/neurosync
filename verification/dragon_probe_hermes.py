"""DragonEEG (LENeuroEEG) connectivity probe — scan, connect, configure, stream.

Read-only diagnostic: scans for 12 s, then if a DragonEEG is present connects,
writes/verifies the amplifier block, starts the signal and measures 6 s of data.
Always disconnects on exit.
"""
import json
import time
import sys

sys.path.insert(0, r"C:\Users\GAMEPOWER\projects\neurosync")

import devices  # noqa: E402
from neurosdk.scanner import Scanner  # noqa: E402
from neurosdk.cmn_types import SensorCommand, SensorState, SensorFamily  # noqa: E402

OUT = {"families": [devices.family_name(f) for f in devices.SCAN_FAMILIES], "found": []}


def scan(seconds=12):
    sc = Scanner(list(devices.SCAN_FAMILIES))
    sc.start()
    found = {}
    try:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            for info in sc.sensors():
                address = str(getattr(info, "Address", "") or "").upper()
                if address:
                    found[address] = info
            time.sleep(0.1)
    finally:
        try:
            sc.stop()
        except Exception as exc:
            OUT["scan_stop_warning"] = str(exc)
    return sc, found


def describe(info):
    # pyneurosdk2 SensorInfo exposes the family as ``SensFamily`` (the
    # ``SensorFamily`` attribute does not exist on it; reading that name with a
    # getattr default returned None and made every Dragon look like "no device").
    family = getattr(info, "SensFamily", None)
    row = {
        "name": getattr(info, "Name", None),
        "address": str(getattr(info, "Address", "") or ""),
        "family": devices.family_name(family),
        "rssi": getattr(info, "RSSI", None),
        "serial": getattr(info, "SerialNumber", None),
        "pairing_required": bool(getattr(info, "PairingRequired", False)),
        "supported_family": devices.describe_sensor_info(info).get("supported"),
    }
    return row


STREAM_S = 6


def main():
    print("scanning families:", OUT["families"], flush=True)
    sc, found = scan()
    OUT["found"] = [describe(i) for i in found.values()]
    print("devices found:", json.dumps(OUT["found"], indent=2), flush=True)
    dragon = [(a, i) for a, i in found.items()
              if getattr(i, "SensFamily", None) == SensorFamily.LENeuroEEG]
    if not dragon:
        OUT["result"] = "no DragonEEG advertising"
        print(json.dumps(OUT, indent=2))
        return
    address, info = dragon[0]
    print("DragonEEG found at", address, "- connecting", flush=True)

    sensor = None
    packets = []
    try:
        sensor = sc.create_sensor(info)
        OUT["connected"] = True
        OUT["device_name"] = sensor.name
        OUT["serial"] = sensor.serial_number
        OUT["battery"] = sensor.batt_power
        OUT["state"] = str(sensor.state)
        supported = sensor.supported_channels
        try:
            items = list(supported.items()) if hasattr(supported, "items") else list(supported)
        except Exception:
            items = []
        OUT["supported_channels_raw"] = [str(x) for x in items][:40]
        names = devices.channel_names(supported if items else None)
        OUT["channels"] = list(names)
        OUT["channel_source"] = ("device table" if items else "documented fallback")

        template = sensor.amplifier_param
        OUT["amp_before"] = {
            "Frequency": devices.family_name(getattr(template, "Frequency", None)),
            "ReferentMode": devices.family_name(getattr(template, "ReferentMode", None)),
            "RespirationOn": getattr(template, "RespirationOn", None),
            "ReferentResistMesureAllow": getattr(template, "ReferentResistMesureAllow", None),
            "ChannelMode_len": len(getattr(template, "ChannelMode", []) or []),
            "ChannelGain_len": len(getattr(template, "ChannelGain", []) or []),
        }
        param = devices.neuroeeg_amplifier_param(template, len(names), fs=250)
        sensor.amplifier_param = param
        check = sensor.amplifier_param
        problems = devices.neuroeeg_amplifier_problems(check, len(names), 250)
        OUT["amp_after"] = {
            "Frequency": devices.family_name(getattr(check, "Frequency", None)),
            "ReferentMode": devices.family_name(getattr(check, "ReferentMode", None)),
            "ChannelMode": [devices.family_name(m) for m in (getattr(check, "ChannelMode", []) or [])],
            "ChannelGain": [devices.family_name(g) for g in (getattr(check, "ChannelGain", []) or [])],
            "ReferentResistMesureAllow": getattr(check, "ReferentResistMesureAllow", None),
        }
        OUT["amp_problems"] = problems

        def on_signal(_sensor, batch):
            for p in batch:
                packets.append(p)

        sensor.signalDataReceived = on_signal
        sensor.exec_command(SensorCommand.StartSignal)
        t0 = time.monotonic()
        while time.monotonic() - t0 < STREAM_S:
            time.sleep(0.1)
        sensor.exec_command(SensorCommand.StopSignal)
        OUT["seconds_streamed"] = round(time.monotonic() - t0, 2)
        OUT["packets"] = len(packets)
        count = len(names)
        rows = []
        for p in packets:
            samples = [float(v) for v in getattr(p, "Samples", [])]
            if samples and len(samples) % count == 0:
                for s in range(0, len(samples), count):
                    rows.append(samples[s:s + count])
        OUT["rows"] = len(rows)
        if rows:
            import statistics
            per = []
            for idx, name in enumerate(names):
                col = [r[idx] for r in rows]
                per.append({
                    "channel": name,
                    "mean_uv": round(statistics.fmean(col) * 1e6, 1),
                    "min_uv": round(min(col) * 1e6, 1),
                    "max_uv": round(max(col) * 1e6, 1),
                    "p2p_uv": round((max(col) - min(col)) * 1e6, 1),
                })
            OUT["per_channel"] = per
            flat = [p["channel"] for p in per if p["p2p_uv"] < 0.5]
            OUT["flat_channels"] = flat
            OUT["stream_ok"] = bool(rows) and len(flat) < max(2, count // 4)
        OUT["battery_after"] = sensor.batt_power
        OUT["state_after"] = str(sensor.state)
        OUT["result"] = "streamed" if OUT.get("stream_ok") else "streamed but flat/implausible"
    except Exception as exc:
        import traceback
        OUT["result"] = "error"
        OUT["error"] = f"{type(exc).__name__}: {exc}"
        OUT["traceback"] = traceback.format_exc()[-1500:]
    finally:
        if sensor is not None:
            for fn in ("StopSignal",):
                try:
                    sensor.exec_command(SensorCommand.StopSignal)
                except Exception:
                    pass
            try:
                sensor.signalDataReceived = None
            except Exception:
                pass
            try:
                sensor.disconnect()
                OUT["disconnected"] = True
            except Exception as exc:
                OUT["disconnect_error"] = str(exc)
    print(json.dumps(OUT, indent=2, default=str))


if __name__ == "__main__":
    main()
