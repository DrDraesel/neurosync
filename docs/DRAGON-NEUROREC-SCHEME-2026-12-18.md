# DragonEEG scheme imported from NeuroREC 3.1 (2026-12-18)

The vendor app **BrainBit NeuroREC 3.1** (Neurotech EEGPro, `C:\Program Files (x86)\Neurotech\Devices\EEGPro\Assets\Meths\`) stores its device schemes as plain XML. We read two of them and keep only the electrode map:

| file | what we took |
|---|---|
| `DragonEEG24.xml` | 24 physical channels: hardware channel number → 10-20 label, overlay id, `EffectiveFd` (500 in the scheme) |
| `MapPointChannel.xml` | schematic head coordinates (515×647 image space) for O1…Fpz, A1, A2, D1–D3 |

No vendor code, binary or artwork was copied. Only labels, channel numbers and the public 10-20 layout, which are facts about the device.

## Hardware numbering (vendor scheme)

```
 0 O1    1 P3    2 C3    3 F3    4 Fp1   5 T5    6 T3    7 F7
 8 O2    9 P4   10 C4   11 F4   12 Fp2  13 T6   14 T4   15 F8
16 D1   17 D2   18 D3   19 Oz   20 Pz   21 Cz   22 Fz   23 Fpz
```

Aux D1–D3 sit at numbers 16–18, midline sites at 19–23. The `Resist` monitor channels (type 106) cover 28 electrodes: the 24 above plus A1, A2, Ref, Bias.

## Important difference from the SDK enum

`neurosdk.cmn_types.EEGChannelId` lists the same names in a **different** numeric order:

```
 1 O1  2 P3  3 C3  4 F3  5 Fp1  6 T5  7 T3  8 F7  9 F8 10 T4 11 T6 12 Fp2
13 F4 14 C4 15 P4 16 O2 17 D1 18 D2 19 OZ 20 PZ 21 CZ 22 FZ 23 FpZ 24 D3
```

So `EEGChannelId.value` must never be used as the device channel number. The app is safe today because it names channels from `supported_channels` (sorted by the device's `Num`) and maps by `Id` → name, not by enum index — but the offline fallback tuple in `devices.py` is in neither order and should not be treated as hardware numbering.

## What is in the repo now

- `tools/import_neurorec_scheme.py` — regenerates the JSON from the installed vendor files (`--meths` to point elsewhere).
- `data/dragon_neurorec_scheme.json` — 24 numbered channels, scalp order, aux order, 28 resist channels, 26 head points.
- `dragon_scheme.py` — loader + `summarise()`.
- `test_dragon_scheme.py` — 5 tests: 24 unique channels, vendor order, scalp set equals the app's documented 21, aux/resist, positions.

Run: `.venv/Scripts/python.exe tools/import_neurorec_scheme.py` then `python -m unittest test_dragon_scheme`.

## NeuroREC features vs NeuroSync — what could be adopted

| NeuroREC 3.1 feature | NeuroSync today | adoptable? |
|---|---|---|
| Scheme DragonEEG 10-20 (24 ch, numbers, overlay) | 21-label set + topomap; names from device | **done via this import** (reference/cross-check) |
| Electrode impedance / Resist for 28 sites | not implemented | yes — same SDK amplifier `EEGChModeSignalResist`; needs a UI + test |
| D1–D3 roles: ECG / EMG / EOG (+ ECG RR) | D1–D3 kept as plain auxiliary channels | partly — roles are a setting; ECG R-peak detection would be new code |
| Event markers / annotations | not implemented | yes — simple session annotation list |
| Data-loss tracking channel | not implemented | yes — packet counter check |
| Photic stimulation (separate `DragonEEG24PhotoStim.xml`) | n/a | only with the wireless stimulator hardware |
| Filters / notch / HP | notch 60/50/off, HP in analysis | already covered |

Reusing NeuroREC's binaries, code or UI assets is not on the table (licensed vendor software); the XML schemes are configuration data and the 10-20 layout is public.
