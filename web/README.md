# vocal-to-tab web UI (P0 + P1 + P2)

Local React + AlphaTab 1.9.0 hardware-style frontend for the FastAPI transcription backend.

## Start after deployment

```bash
# Backend (from repo root)
.\.venv\Scripts\python.exe -m uvicorn vocal_to_tab.api:app --reload --port 8000

# Frontend (from web/)
npm install
npm run dev
```

Open `http://localhost:5173`. The Vite dev server proxies `/api` to `http://localhost:8000`, serves the local SoundFont at `/soundfont/sonivox.sf2`, and the backend exposes `GET /health` for health checks. For a production bundle run `npm run build` and serve `web/dist/`.

## Quick user guide

1. **Demo first**: a short built-in AlphaTex melody loads immediately — press **▶ PLAY** (or `Space` / `K`) to test playback without uploading anything.
2. **Generate**: drop an isolated vocal stem (`.mp3`, `.wav`, `.flac`, max 50 MB) or use **CHOOSE FILE**. Preview the audio locally, pick `CLEAN` or `EXPRESSIVE`, choose an instrument, then **GENERATE TAB**. **CANCEL** aborts the in-flight request; errors show a **RETRY** button.
3. **Transport**: Play/Pause, Stop, seek slider with monospace elapsed/total time, speed presets `25%–150%`, **↻ LOOP** (drag the seek bar or the sheet to select a loop range; **CLR** clears it), **COUNT-IN**, **METRO**, master **VOL**, and **↓ .TEX** to save the current AlphaTex.
4. **Shortcuts**: `Space` / `K` play-pause, `←` / `→` seek ±2 s, `L` loop, `M` metronome, `+` / `=` and `-` speed ±5%, `?` help panel (`Esc` closes). Click a note on the sheet to seek.
5. **Theme**: top-right **◐ DARK / ☼ LIGHT** toggle; persisted in `localStorage` under `vocal-to-tab-theme` and applied to both the UI and AlphaTab notation colors.

## P1 practice & output

- **Display / Notation**: `TAB ONLY`, `SCORE ONLY`, `BOTH` (`StaveProfile`), `HORIZONTAL` / `PAGE` layout, and zoom `50%–200%` in 10% steps.
- **Live fretboard**: 6-string strip (frets 0–15) highlights the notes of the currently sounding beat via `activeBeatsChanged`.
- **Instrument & transpose**: post-transcription `CLEAN` (GM 27), `STEEL` (25), `OVERDRIVE` (29) plus `±24` semitones and `RESET`. Real jobs call `POST /api/render/{job_id}` and keep AlphaTex, playback and downloads on the same cached variant; the demo edits AlphaTex client-side.
- **Navigation & loop sections**: jump to bar (or `LOOP BAR`), save named loop ranges per song in `localStorage`, click a chip to jump and loop it, `✕` deletes.
- **Speed trainer**: chooses start/step/target %, raises playback speed on each loop wrap (`playerFinished`) until the target is reached.
- **Output panel**: compact `TEMPO / KEY / TUNING / NOTES` strip, `.tex` (client-side), `.mid`, `.gp3`, `.mp3` (backend exports for transcribed jobs), **COPY ALPHATEX** with `COPIED` feedback, and **PRINT / PDF** (`@media print` prints the sheet only in light notation colors).

## P2 extras

- **Remembered settings**: zoom, layout, notation view, speed, volume, metronome, count-in and theme persist in `localStorage` (`vocal-to-tab-settings`, `vocal-to-tab-theme`).
- **Recent songs**: **◷ RECENT** drawer keeps the last 10 transcribed/loaded songs (`vocal-to-tab-recent`); one-click **↺ LOAD** re-renders an active backend job via `POST /api/render/{job_id}`, or reloads the inline demo. Expired jobs display a readable message and prompt re-upload.
- **Shareable link**: **⧉ COPY LINK** encodes view/practice settings plus demo instrument/transpose or `job_id` + variant into URL query params; opening that URL restores settings safely. Permanent cross-device links for uploaded songs need backend storage.
- **A/B: SYNTH / ORIGINAL**: appears when a local audio file is loaded. `SYNTH` plays AlphaTab guitar; `ORIGINAL` mutes the synth (`masterVolume = 0`) and plays the local `<audio>` from the approximate cursor position, with **APPROX SYNC** labeling (quantized tab drifts from continuous vocal audio).
- **TEX EDITOR**: collapsible monospace AlphaTex panel with **APPLY** (pre-validated with `AlphaTexImporter`, then `api.tex(...)` in `try/catch`), **UNDO / REDO** of applied edits, and **RESET TO TRANSCRIBED**. Manual edits are client-side; `.mid` / `.gp3` / `.mp3` exports still reflect the transcribed base until the backend accepts raw AlphaTex.
