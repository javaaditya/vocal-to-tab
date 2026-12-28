# vocal-to-tab web UI (P0)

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

## P0 quick user guide

1. **Demo first**: a short built-in AlphaTex melody loads immediately — press **▶ PLAY** (or `Space` / `K`) to test playback without uploading anything.
2. **Generate**: drop an isolated vocal stem (`.mp3`, `.wav`, `.flac`, max 50 MB) or use **CHOOSE FILE**. Preview the audio locally, pick `CLEAN` or `EXPRESSIVE`, choose an instrument, then **GENERATE TAB**. **CANCEL** aborts the in-flight request; errors show a **RETRY** button.
3. **Transport**: Play/Pause, Stop, seek slider with monospace elapsed/total time, speed presets `25%–150%`, **↻ LOOP** (drag the seek bar or the sheet to select a loop range; **CLR** clears it), **COUNT-IN**, **METRO**, master **VOL**, and **↓ .TEX** to save the current AlphaTex.
4. **Shortcuts**: `Space` / `K` play-pause, `←` / `→` seek ±2 s, `L` loop, `M` metronome. Click a note on the sheet to seek.
5. **Theme**: top-right **◐ DARK / ☼ LIGHT** toggle; persisted in `localStorage` under `vocal-to-tab-theme` and applied to both the UI and AlphaTab notation colors.
