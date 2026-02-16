# Karaoke System

A Python CLI karaoke helper that can:

- Fetch song lyrics (with synchronized timestamps when available) from LRCLIB.
- Translate lyrics to another language for multilingual karaoke.
- Modulate the key of a local audio track by semitones.
- Skip long introductions and endings.
- Skip instrumental gaps between lyric lines.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python karaoke.py process \
  --audio ./song.wav \
  --title "La Vie en rose" \
  --artist "Édith Piaf" \
  --display-lang en \
  --key-shift 2 \
  --skip-intro \
  --skip-outro \
  --skip-instrumental \
  --output ./song_karaoke.wav
```

### Notes

- "Any song" and "any language" depend on available data from the lyric source.
- Instrumental skipping is derived from synchronized lyric timing (gaps between lyric lines).
- Input audio should preferably be WAV for best compatibility.
