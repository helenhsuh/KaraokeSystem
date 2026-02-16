#!/usr/bin/env python3
"""CLI for a karaoke system with lyrics, translation, key modulation, and smart skipping."""

from __future__ import annotations

import argparse
import dataclasses
import re
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

try:
    import requests
except Exception:  # pragma: no cover
    requests = None

try:
    import librosa
    import soundfile as sf
except Exception:  # pragma: no cover - surfaced at runtime with clear message
    librosa = None
    sf = None

try:
    from deep_translator import GoogleTranslator
except Exception:  # pragma: no cover
    GoogleTranslator = None


@dataclasses.dataclass(frozen=True)
class LyricLine:
    time_seconds: float
    text: str


class KaraokeSystem:
    """End-to-end karaoke workflow coordinator."""

    def __init__(self, lyrics_timeout_s: int = 15) -> None:
        self.lyrics_timeout_s = lyrics_timeout_s

    def fetch_lyrics(self, title: str, artist: str) -> dict:
        """Fetch lyrics metadata and synchronized lines from LRCLIB."""
        if requests is None:
            raise RuntimeError("requests is required for lyric retrieval. Install requirements.")

        response = requests.get(
            "https://lrclib.net/api/get",
            params={"track_name": title, "artist_name": artist},
            timeout=self.lyrics_timeout_s,
        )
        response.raise_for_status()
        return response.json()

    @staticmethod
    def parse_synced_lyrics(synced_lyrics: str | None) -> List[LyricLine]:
        """Parse [mm:ss.xx] synced lyric lines into structured objects."""
        if not synced_lyrics:
            return []

        pattern = re.compile(r"\[(\d{2}):(\d{2})(?:\.(\d{1,2}))?\](.*)")
        parsed: List[LyricLine] = []

        for raw_line in synced_lyrics.splitlines():
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            match = pattern.match(raw_line)
            if not match:
                continue
            minute, second, centisecond, text = match.groups()
            fraction = int(centisecond or 0) / (100 if centisecond else 1)
            time_seconds = int(minute) * 60 + int(second) + fraction
            parsed.append(LyricLine(time_seconds=time_seconds, text=text.strip()))

        return sorted(parsed, key=lambda x: x.time_seconds)

    def translate_lyrics(self, lyrics: str, target_language: str) -> str:
        """Translate lyrics text to a target language."""
        if not target_language:
            return lyrics
        if GoogleTranslator is None:
            raise RuntimeError(
                "deep-translator is required for translation. Install from requirements.txt"
            )
        return GoogleTranslator(source="auto", target=target_language).translate(lyrics)

    @staticmethod
    def infer_skip_regions(
        lyric_lines: Sequence[LyricLine],
        audio_duration_s: float,
        instrumental_gap_threshold_s: float = 12.0,
        edge_padding_s: float = 1.0,
    ) -> dict:
        """Infer intro/outro/instrumental regions from lyric timing gaps."""
        if not lyric_lines:
            return {
                "intro": (0.0, 0.0),
                "outro": (audio_duration_s, audio_duration_s),
                "instrumentals": [],
            }

        first_line = lyric_lines[0].time_seconds
        last_line = lyric_lines[-1].time_seconds

        intro_end = max(0.0, first_line - edge_padding_s)
        outro_start = min(audio_duration_s, last_line + edge_padding_s)

        instrumentals: List[Tuple[float, float]] = []
        for previous, current in zip(lyric_lines, lyric_lines[1:]):
            gap = current.time_seconds - previous.time_seconds
            if gap >= instrumental_gap_threshold_s:
                start = previous.time_seconds + edge_padding_s
                end = current.time_seconds - edge_padding_s
                if end > start:
                    instrumentals.append((start, end))

        return {
            "intro": (0.0, intro_end),
            "outro": (outro_start, audio_duration_s),
            "instrumentals": instrumentals,
        }

    @staticmethod
    def _build_keep_intervals(
        duration_s: float,
        skip_regions: Iterable[Tuple[float, float]],
    ) -> List[Tuple[float, float]]:
        """Convert skip regions into contiguous keep intervals."""
        cleaned = sorted(
            (max(0.0, s), min(duration_s, e))
            for s, e in skip_regions
            if e > s and s < duration_s
        )
        merged: List[Tuple[float, float]] = []
        for start, end in cleaned:
            if not merged or start > merged[-1][1]:
                merged.append((start, end))
            else:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))

        keep: List[Tuple[float, float]] = []
        cursor = 0.0
        for start, end in merged:
            if start > cursor:
                keep.append((cursor, start))
            cursor = max(cursor, end)
        if cursor < duration_s:
            keep.append((cursor, duration_s))
        return keep

    def process_audio(
        self,
        audio_path: Path,
        output_path: Path,
        key_shift_semitones: float,
        skip_intro: bool,
        skip_outro: bool,
        skip_instrumental: bool,
        lyric_lines: Sequence[LyricLine],
    ) -> dict:
        """Apply key modulation and structural skipping to an audio file."""
        if np is None or librosa is None or sf is None:
            raise RuntimeError(
                "numpy, librosa, and soundfile are required for audio processing. Install requirements."
            )

        audio, sr = librosa.load(str(audio_path), sr=None, mono=True)
        duration_s = len(audio) / sr

        structure = self.infer_skip_regions(lyric_lines=lyric_lines, audio_duration_s=duration_s)

        skip_regions: List[Tuple[float, float]] = []
        if skip_intro:
            skip_regions.append(structure["intro"])
        if skip_outro:
            skip_regions.append(structure["outro"])
        if skip_instrumental:
            skip_regions.extend(structure["instrumentals"])

        keep_intervals = self._build_keep_intervals(duration_s, skip_regions)

        chunks = []
        for start, end in keep_intervals:
            s_idx = int(start * sr)
            e_idx = int(end * sr)
            chunks.append(audio[s_idx:e_idx])

        processed = np.concatenate(chunks) if chunks else np.zeros(0, dtype=audio.dtype)

        if key_shift_semitones:
            processed = librosa.effects.pitch_shift(
                processed,
                sr=sr,
                n_steps=key_shift_semitones,
            )

        sf.write(str(output_path), processed, sr)

        return {
            "input_duration_seconds": round(duration_s, 2),
            "output_duration_seconds": round(len(processed) / sr if sr else 0.0, 2),
            "keep_intervals": keep_intervals,
            "skipped_regions": skip_regions,
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Karaoke system CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    process = sub.add_parser("process", help="Process an audio track for karaoke")
    process.add_argument("--audio", type=Path, required=True, help="Path to input WAV/Audio")
    process.add_argument("--output", type=Path, required=True, help="Path to output WAV")
    process.add_argument("--title", required=True, help="Song title")
    process.add_argument("--artist", required=True, help="Artist name")
    process.add_argument(
        "--display-lang",
        default="",
        help="Optional translated lyric language code (e.g., en, es, fr)",
    )
    process.add_argument(
        "--key-shift",
        type=float,
        default=0.0,
        help="Semitone shift (+/-) for key modulation",
    )
    process.add_argument("--skip-intro", action="store_true", help="Skip intro section")
    process.add_argument("--skip-outro", action="store_true", help="Skip ending section")
    process.add_argument(
        "--skip-instrumental",
        action="store_true",
        help="Skip long instrumental gaps",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    system = KaraokeSystem()

    lyrics_data = system.fetch_lyrics(title=args.title, artist=args.artist)
    plain_lyrics = lyrics_data.get("plainLyrics", "")
    synced_lines = system.parse_synced_lyrics(lyrics_data.get("syncedLyrics"))

    display_lyrics = plain_lyrics
    if args.display_lang:
        display_lyrics = system.translate_lyrics(plain_lyrics, args.display_lang)

    result = system.process_audio(
        audio_path=args.audio,
        output_path=args.output,
        key_shift_semitones=args.key_shift,
        skip_intro=args.skip_intro,
        skip_outro=args.skip_outro,
        skip_instrumental=args.skip_instrumental,
        lyric_lines=synced_lines,
    )

    print("=== Karaoke Process Complete ===")
    print(f"Track: {args.title} - {args.artist}")
    print(f"Output audio: {args.output}")
    print(f"Input duration (s): {result['input_duration_seconds']}")
    print(f"Output duration (s): {result['output_duration_seconds']}")
    print("\n--- Lyrics (display) ---")
    print(display_lyrics or "(No lyrics found)")


if __name__ == "__main__":
    main()
