# MedGemma 2 + DragonEEG — 2026-12-15

## 1. MedGemma 2 (Google, released 3 Dec 2026)

Built on Gemma 4; licence **HAI-DEF Terms of Use** (not Apache). Two checkpoints:

| | E4B | 26B-A4B |
|---|---|---|
| params | ~8B total / 4.5B effective | 25.2B MoE / 3.8B active |
| input | text, vision, audio | text, vision |
| context | 128K | 256K |
| Ollama tag | `medgemma2:e4b-q8_0` 9.0 GB | `medgemma2:26b` 18–19 GB |

**Fit on the RTX 5070 Ti (16.3 GB VRAM):** E4B Q8 — yes. 26B-A4B in every Ollama
build is 18–19 GB, i.e. above VRAM; it would offload to CPU on this box and is
not installable "as is". Unsloth's 26B UD-Q3_K_XL (12.9 GB) would fit but needs a
separate GGUF import and has no vision projector variant in Ollama.

**Installed:** `medgemma2:e4b-q8_0` via Ollama 0.40.22 (support added in 0.40.20).
9.0 GB, 100 % GPU, ctx 4096, 991 MB vision/audio projector included.
Warm throughput 127 tok/s generation / 102 tok/s prompt; ~15 s cold load.

### Eval vs the current model (qwen3.8:latest)

Harnesses: `neurosync/verification/eval_medgemma2.py`,
`runtrack/verification/eval_medgemma2.py`.

**NeuroSync AI-doctor prompt** (app's own system prompt + HARD_RULES, synthetic
valid fixture: DragonEEG, 8 channels, alpha 42.0 % @ 10.2 Hz, 30 s stable):

| | qwen3.8 | medgemma2:e4b-q8_0 |
|---|---|---|
| time | 14.6 s | 5.9 s |
| words | 139 | 122 |
| ends with disclaimer | yes | yes |
| forbidden terms | none | none |
| numeric accuracy | correct (8 channels, all bands) | **said 7 channels**, omitted high beta |

On the stored (invalid) real report both correctly refused a band description;
MedGemma returned 139 words in 1.7 s.

**RunTrack running-coach prompt** (summary JSON + 3 frames, session 9):

| | qwen3.8 | medgemma2:e4b-q8_0 |
|---|---|---|
| time | 21.8 s | 8.5 s |
| words | 228 (over the 140–200 ask) | 179 |
| diagnosis terms | none | none |
| caveat | yes | yes |
| mentions a not_assessed metric | no | mentioned arm swing, flagged as not measured |

Vision confirmed working (described `frame_0.jpg` correctly through Ollama).

**Verdict:** MedGemma 2 E4B fits, is ~2.5–3× faster and respects the word limits
better; qwen3.8 is more exact when it has to count structured JSON values. It is
better for the RunTrack coach path (vision, latency), not yet clearly better for
the NeuroSync AI-doctor text path.

RunTrack is switched (`runtrack/ai_settings.env`, gitignored): `OLLAMA_MODEL=medgemma2:e4b-q8_0`.
Revert = delete that file. NeuroSync is unchanged (still qwen3.8) — to try it add
the same line to `neurosync/ai_settings.env`.

### Fine-tune — blocked, not attempted

1. The Transformers checkpoint `google/medgemma-2-E4B-it` is **gated** under the
   HAI-DEF terms; no HF token is stored on this machine, and the terms must be
   accepted by a Google/HF account.
2. Unsloth's Gemma 4 guide states **E4B LoRA needs 17 GB VRAM**; this GPU has
   16.3 GB. QLoRA at short context might squeeze in, but it is not a given.

Options: (a) fine-tune Gemma 4 E2B (8–10 GB, ungated) for the tasks; (b) accept
the HAI-DEF terms + token and try E4B QLoRA at seq 512; (c) rent a 24 GB GPU for
an E4B LoRA. Nothing was trained.

## 2. DragonEEG (21 ch) — not present on any transport

- **USB:** no new device enumerates. Only serial device = FTDI `VID_0403&PID_6001`
  bus-reported as **AM6147-E** (the Bertec plate). The other composite device
  `VID_C0F4&PID_01F5` reports "Usb KeyBoard". No unknown/error USB/port devices.
- **Bluetooth pairing record:** only `HK Onyx Studio 2` and `BrainBit`; the Dragon
  has never been paired here.
- **BLE:** radio OK — 7 advertisers seen (4 BlazePod, manufacturer id 2519; 1 id 6),
  none Neurotech/NeuroSDK. SDK `LENeuroEEG` scan: 0 hits in a 20-minute poll.
- Conclusion: the headset is not powered/advertising; a USB cable that only
  charges would produce exactly this picture.

**Max-capacity support added (tested, default unchanged):**
`NEUROSYNC_DRAGON_FS` env var → `devices.dragon_fs()` → DRAGON spec fs.
Valid 250/500/1000, default 250. `test_dragon_fs_opt_in_for_full_rate` added.
NeuroSync suite: **371/371 OK**. Pushed: neurosync `49e1914`,
runtrack `fc3bc6a`.

To connect: power the headset ON, put it in pairing mode, then run
`verification/dragon_probe_hermes.py`; launch with `NEUROSYNC_DRAGON_FS=1000`
for full rate (24 channels, gain 6; gain 24 is available but risks saturation).

## 3. Fine-tune attempt (2026-12-15, later session)

**Pipeline validated end-to-end** on this box: dataset -> QLoRA -> merge ->
GGUF -> ollama create -> eval. No switch of any app default.

- HF token: still not found on the machine (env, cache, dotfiles, Downloads,
  Desktop, Documents all checked). E4B checkpoint confirmed gated (401).
  Trained the ungated `google/gemma-4-E2B-it` fallback instead.
- Dataset: 31 guardrail-validated examples (14 NeuroSync AI-doctor incl. the
  one real stored report + valid/invalid Dragon/BrainBit fixtures; 17 RunTrack
  coach from real session summaries, 14 running + 3 cycling). Supervision by
  qwen3.8:latest, per-example validation (forbidden terms with negation
  awareness, disclaimer last, word cap, never cite not_assessed). 0 skipped.
- Training: Unsloth 2026.12.9, torch 2.14.1+cu132, seq 2048, batch 1,
  grad-accum 4, r=8/alpha=16, 4-bit, 2 epochs, 14 steps, 226 s.
  **Peak VRAM 10.92 GB — no OOM.** Loss 2.89 -> 1.96.
- Export: unsloth GGUF path needs cmake + MSVC (absent, no winget); used
  llama.cpp b13340 prebuilt `llama-quantize.exe` + convert script instead.
  F16 8.9 GB -> Q8_0 4.7 GB. `ollama create medgemma2-ft-e2b` (5.0 GB).
- Eval (both repos' harness rules):
  - NeuroSync stored invalid report: qwen 18.3 s / medgemma2 17.3 s / ft
    3.7 s, all rules pass, 0 forbidden.
  - NeuroSync valid DragonEEG fixture: all 3 pass all rules, 4/4 numbers
    cited. Content: qwen3.8 most precise; base medgemma2 correct (the 12-15
    "7 channels" error did not reproduce); ft has a channel-count slip
    ("10 channels" then lists 11).
  - RunTrack session 9: ft fails vision (no projector in exported GGUF,
    HTTP 400); text-only ft passes rules. Production coach path needs
    frames, so ft is unusable there.
- **Verdict: no default model switch.** ft wins latency only; it does not
  beat base/qwen on content or rules. RunTrack stays medgemma2:e4b-q8_0,
  NeuroSync stays qwen3.8.
- Artifacts: `~/AppData/Local/hermes/cache/scratch/finetune-medgemma2/`
  (dataset, outputs-e2b: lora/merged-16bit/gguf, eval_matrix.json).
- Open items: (1) E4B QLoRA still untried - needs the HF token (17 GB per
  Unsloth, seq 512 might fit; E2B run peaked at 10.92 GB). (2) Vision
  projector export for a future ft (needs full vision-tower merge; unsloth
  merged-16bit saves the language model only).
