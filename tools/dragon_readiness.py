"""One-command DragonEEG readiness check (PC side).

Prints PASS/FAIL for every PC-side precondition, then listens for the headset.
Exit 0 = headset advertising and ready to pair; 2 = PC ready, headset not seen.
"""
import asyncio
import json
import subprocess
import sys
import time

sys.path.insert(0, r"C:\Users\GAMEPOWER\projects\neurosync\.venv\Lib\site-packages")


def ps(cmd):
    out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                         capture_output=True, text=True, timeout=60).stdout
    return out.strip()


def line(ok, label, detail=""):
    print(("PASS  " if ok else "FAIL  ") + label + ((" — " + detail) if detail else ""), flush=True)


def main():
    print("DragonEEG readiness — PC side\n")
    devs = ps('Get-PnpDevice -PresentOnly -Class Bluetooth | Select-Object Status,FriendlyName | ConvertTo-Json -Compress')
    try:
        devs = json.loads(devs) if devs.startswith("[") else [json.loads(devs)]
    except Exception:
        devs = []
    names = [d.get("FriendlyName", "") for d in devs if d.get("Status") == "OK"]
    asus = any("ASUS" in n for n in names)
    line(asus, "ASUS USB-BT500 present and OK (leave it plugged in)", "; ".join(names) or "none")
    errors = [d.get("FriendlyName", "") for d in devs if d.get("Status") != "OK"]
    if errors:
        print("      note: other radios in Error (not used): " + ", ".join(errors))

    paired = ps('Get-ChildItem "HKLM:\\SYSTEM\\CurrentControlSet\\Services\\BTHPORT\\Parameters\\Devices" -ErrorAction SilentlyContinue | ForEach-Object { (Get-ItemProperty $_.PSPath -ErrorAction SilentlyContinue).Name } | ForEach-Object { [Text.Encoding]::UTF8.GetString($_).Trim([char]0) } | Where-Object { $_ }')
    print("      previously paired:", paired.replace("\r\n", " | ") or "none")

    usb = ps('Get-PnpDevice -PresentOnly -Class Ports | Select-Object -ExpandProperty FriendlyName')
    print("      COM ports:", usb.replace("\r\n", " | ") or "none")

    from neurosdk.cmn_types import SensorFamily
    from neurosdk.scanner import Scanner

    print("\nScanning BLE for NeuroEEG (LENeuroEEG) for 20 s ...")
    sc = Scanner([SensorFamily.LENeuroEEG])
    sc.start()
    hits = []
    deadline = time.time() + 20
    try:
        while time.time() < deadline and not hits:
            time.sleep(2)
            hits = sc.sensors()
    finally:
        sc.stop()
    if hits:
        for h in hits:
            line(True, "headset advertising", f"{h.Name} {h.Address} rssi {h.RSSI}")

    try:
        from bleak import BleakScanner

        async def dump():
            d = await BleakScanner.discover(timeout=10, return_adv=True)
            for _, v in d.items():
                print("      advert:", v[0].name, v[0].address, "rssi", v[1].rssi,
                      "mfr", list(v[1].manufacturer_data.keys())[:2])

        print("\nBLE radio check (what the adapter hears):")
        asyncio.run(dump())
    except Exception as exc:
        print("bleak check skipped:", exc)

    if hits:
        print("\nHEADLESS READY: run  verification/dragon_probe_hermes.py  then launch the app "
              "with NEUROSYNC_DRAGON_FS=1000.")
        return 0
    print("\nPC READY, HEADSET NOT SEEN. Checklist: headset ON + pairing mode LED, phone app "
          "force-closed (it holds the BLE link), within 1-2 m, ASUS dongle plugged.")
    return 2


sys.exit(main())
