# Project Instructions: vocal-to-tab

## Vision & Architecture
A local audio-to-guitar-tab pipeline and future interactive web player (alphaTab).
Inputs: isolated vocal MP3/WAV stems (future: stem separation from YT/IG/MP3).
Outputs: Structured `SongScore` IR -> MIDI (`.mid`), alphaTex (for alphaTab), and MusicXML (for TuxGuitar).

## Strict Pipeline Rules
1. **Monophonic Pitch Extraction Only:** Use `librosa.pyin` (or `torchcrepe` later) for fundamental frequency ($f_0$) + voiced probability. Never hallucinate stacked polyphonic chords from vocal stems.
2. **Rich Data Model (`models.py`):** Every note uses a typed dataclass (`NoteEvent`, `TabNote`, `Articulation`). Keep hooks ready for `slide`, `hammer_on`, `pull_off`, `vibrato`, `bend`, `harmonic`, `pinch_harmonic`, `whammy`.
3. **Playable Fretboard Optimizer (`core/optimizer.py`):**
   - Use Dynamic Programming / Viterbi algorithm over standard tuning `E2 A2 D3 G3 B3 E4` (MIDI `40, 45, 50, 55, 59, 64`).
   - **Closed-box bias:** Strongly penalize open strings (fret 0) unless forced, and penalize fret jumps > 4 frets.
   - **Style-aware string preference:** Support a `tone_profile` parameter (`"warm"` favors lower/thicker strings like G/D; `"bright"` favors higher strings like B/E).
   - **Literal mapping + transposition hint:** Map raw vocal MIDI pitches literally first, then report a suggested transposition offset (in semitones) if notes fall outside comfortable guitar range.
4. **Auto Key Detection:** Infer key automatically (e.g., Krumhansl-Schmuckler profile or `music21` / pitch-class histogram) with optional CLI override (`--key`).
5. **No UI Bloat in Core:** Keep `src/vocal_to_tab/` completely decoupled from any GUI or web framework. CLI entry point lives in `__main__.py`.

## Code & Testing Conventions
- Python 3.10+, type hints on all public functions, dataclasses for data structures.
- Keep functions small, pure, and testable—no hidden global state.
- Always add/update `pytest` unit tests in `tests/` when changing `smooth.py` or `optimizer.py`.
- Run `pytest` after every code change to verify.
- Never commit files in `input/` or `output/`.

