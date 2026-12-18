"""Import the NeuroREC (Neurotech) DragonEEG scheme into a plain JSON map.

Source files (installed with BrainBit NeuroREC 3.1, read-only):
  Assets/Meths/DragonEEG24.xml      device channel <-> electrode label numbering
  Assets/Meths/MapPointChannel.xml   schematic 10-20 point coordinates per scheme

Writes data/dragon_neurorec_scheme.json. Only labels, channel numbers and the
public 10-20 layout are extracted; no vendor code, artwork or binaries are copied.
"""
import argparse
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_METHS = Path(r"C:\Program Files (x86)\Neurotech\Devices\EEGPro\Assets\Meths")
OUT = Path(__file__).resolve().parents[1] / "data" / "dragon_neurorec_scheme.json"
EEG_PREFIX = "Channel - EEG "
RESIST_PREFIX = "Channel - Resist "


def norm_label(raw):
    """Vendor writes OZ/PZ/CZ/FZ/FpZ; the app uses Oz/Pz/Cz/Fz/Fpz."""
    raw = raw.strip()
    return raw[:1].upper() + raw[1:].lower()


def sha256(path):
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def read_channels(xml_path):
    root = ET.parse(xml_path).getroot()
    eeg, resist = [], []
    for ch in root.iter("Channel"):
        a = ch.attrib
        caption = a.get("Caption", "")
        if a.get("IsDevChannel") == "true" and a.get("IsMonitorChannel") == "false" \
                and a.get("IsPhysicalChannel") == "true" and a.get("Type") == "0":
            eeg.append({
                "number": int(a["Number"]),
                "label": norm_label(caption.replace(EEG_PREFIX, "", 1)),
                "overlay_id": int(a.get("PlaceOverlayDescription", "-1")),
                "fd": int(a.get("EffectiveFd", "0")),
                "signal_number": int(a.get("SignalNumber", "0")),
            })
        elif a.get("Type") == "106" and caption.startswith(RESIST_PREFIX):
            resist.append({"label": norm_label(caption.replace(RESIST_PREFIX, "", 1)),
                           "overlay_id": int(a.get("PlaceOverlayDescription", "-1"))})
    eeg.sort(key=lambda c: c["number"])
    resist.sort(key=lambda c: c["overlay_id"])
    return eeg, resist


def read_positions(xml_path, wanted):
    root = ET.parse(xml_path).getroot()
    best = None
    for scheme in root.iter("MapPointChannels"):
        points = {}
        for p in scheme.iter("Point"):
            name = p.find("Name").get("en") if p.find("Name") is not None else None
            if name and name not in points:
                points[norm_label(name)] = {"left": int(p.get("Left")), "top": int(p.get("Top"))}
        score = len(set(points) & set(wanted))
        if best is None or score > best[0]:
            best = (score, scheme.get("Id"), int(scheme.get("ImageCartAnalysisWidth", "0")),
                    int(scheme.get("ImageCartAnalysisHeight", "0")), points)
    score, scheme_id, width, height, points = best
    wanted_points = {k: v for k, v in points.items() if k in wanted}
    return {"scheme_id": scheme_id, "image_width": width, "image_height": height,
            "matched": score, "points": wanted_points}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meths", default=str(DEFAULT_METHS))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    meths = Path(args.meths)
    meth = meths / "DragonEEG24.xml"
    mappts = meths / "MapPointChannel.xml"
    if not meth.exists() or not mappts.exists():
        print("missing vendor scheme files under", meths)
        return 2

    eeg, resist = read_channels(meth)
    labels = [c["label"] for c in eeg]
    positions = read_positions(mappts, labels + ["A1", "A2"])
    first = [c for c in eeg if not re.match(r"^D[1-9]$", c["label"], re.I)]
    out = {
        "source": {"product": "BrainBit NeuroREC 3.1 (Neurotech EEGPro assets)",
                   "DragonEEG24.xml": sha256(meth), "MapPointChannel.xml": sha256(mappts),
                   "imported_at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        "channels": eeg,
        "hardware_order": labels,
        "scalp_order": [c["label"] for c in first],
        "aux_order": [c["label"] for c in eeg if c["label"] not in {x["label"] for x in first}],
        "resist_channels": resist,
        "positions": positions,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("channels:", len(eeg), labels)
    print("resist:", len(resist), [r["label"] for r in resist][:6], "...")
    print("positions matched:", positions["matched"], "of", len(labels) + 2,
          "(scheme", positions["scheme_id"], positions["image_width"], "x", positions["image_height"], ")")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
