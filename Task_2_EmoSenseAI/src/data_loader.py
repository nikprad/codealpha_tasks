"""Inventory and validate locally supplied RAVDESS speech audio."""

from __future__ import annotations

import argparse
import hashlib
import wave
from dataclasses import dataclass
from pathlib import Path

EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

ACTOR_IDS = tuple(range(1, 25))
STATEMENT_IDS = ("01", "02")
REPETITION_IDS = ("01", "02")


@dataclass(frozen=True)
class RavdessMetadata:
    actor_id: int
    emotion_code: str
    emotion: str


@dataclass(frozen=True)
class AudioRecord:
    path: Path
    actor_id: int
    emotion_code: str
    emotion: str
    sample_rate: int
    channels: int
    sample_width: int
    frames: int


@dataclass(frozen=True)
class CorruptAudio:
    path: Path
    reason: str


@dataclass(frozen=True)
class DatasetScan:
    records: tuple[AudioRecord, ...]
    missing_files: tuple[Path, ...]
    corrupt_files: tuple[CorruptAudio, ...]
    duplicate_groups: tuple[tuple[Path, ...], ...]
    unexpected_files: tuple[Path, ...]


def parse_ravdess_filename(filename: str | Path) -> RavdessMetadata:
    """Parse and validate a RAVDESS audio-speech filename."""
    name = Path(filename).name
    if Path(name).suffix.lower() != ".wav":
        raise ValueError("expected a .wav file")

    fields = Path(name).stem.split("-")
    if len(fields) != 7 or any(not field.isdigit() for field in fields):
        raise ValueError("expected seven numeric filename fields")

    modality, vocal_channel, emotion_code, intensity, statement, repetition, actor = fields
    if modality != "03" or vocal_channel != "01":
        raise ValueError("file is not an audio-only speech recording")
    if emotion_code not in EMOTIONS:
        raise ValueError(f"unknown emotion code: {emotion_code}")
    if actor not in {f"{actor_id:02d}" for actor_id in ACTOR_IDS}:
        raise ValueError(f"unknown actor id: {actor}")
    if statement not in STATEMENT_IDS:
        raise ValueError(f"unknown statement id: {statement}")
    if repetition not in REPETITION_IDS:
        raise ValueError(f"unknown repetition id: {repetition}")

    valid_intensities = ("01",) if emotion_code == "01" else ("01", "02")
    if intensity not in valid_intensities:
        raise ValueError(f"invalid intensity for emotion {emotion_code}: {intensity}")

    return RavdessMetadata(
        actor_id=int(actor),
        emotion_code=emotion_code,
        emotion=EMOTIONS[emotion_code],
    )


def _expected_relative_paths() -> tuple[Path, ...]:
    expected: list[Path] = []
    for actor_id in ACTOR_IDS:
        actor_folder = f"Actor_{actor_id:02d}"
        actor_field = f"{actor_id:02d}"
        for emotion_code in EMOTIONS:
            intensities = ("01",) if emotion_code == "01" else ("01", "02")
            for intensity in intensities:
                for statement in STATEMENT_IDS:
                    for repetition in REPETITION_IDS:
                        filename = (
                            f"03-01-{emotion_code}-{intensity}-"
                            f"{statement}-{repetition}-{actor_field}.wav"
                        )
                        expected.append(Path(actor_folder) / filename)
    return tuple(expected)


def _validate_wave_file(path: Path) -> tuple[int, int, int, int]:
    """Return WAV parameters after verifying the declared audio frames exist."""
    with wave.open(str(path), "rb") as audio:
        channels = audio.getnchannels()
        sample_width = audio.getsampwidth()
        sample_rate = audio.getframerate()
        frames = audio.getnframes()
        if channels < 1 or sample_width < 1 or sample_rate < 1 or frames < 1:
            raise ValueError("invalid WAV audio parameters")

        frame_data = audio.readframes(frames)
        expected_bytes = frames * channels * sample_width
        if len(frame_data) != expected_bytes:
            raise ValueError(
                f"truncated audio frames: expected {expected_bytes} bytes, "
                f"read {len(frame_data)}"
            )
    return sample_rate, channels, sample_width, frames


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as audio_file:
        for chunk in iter(lambda: audio_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scan_ravdess_dataset(root: str | Path = Path("data/raw")) -> DatasetScan:
    """Find expected RAVDESS speech files, validate WAV data, and report duplicates."""
    root_path = Path(root)
    expected_paths = _expected_relative_paths()
    missing_files = tuple(
        root_path / relative_path
        for relative_path in expected_paths
        if not (root_path / relative_path).is_file()
    )

    wav_paths = (
        sorted(
            (path for path in root_path.rglob("*") if path.is_file() and path.suffix.lower() == ".wav"),
            key=lambda path: str(path).lower(),
        )
        if root_path.is_dir()
        else []
    )
    expected_set = set(expected_paths)
    records: list[AudioRecord] = []
    corrupt_files: list[CorruptAudio] = []
    unexpected_files: list[Path] = []
    hashes: dict[str, list[Path]] = {}

    for path in wav_paths:
        is_corrupt = False
        try:
            metadata = parse_ravdess_filename(path.name)
        except ValueError:
            unexpected_files.append(path)
            metadata = None

        try:
            sample_rate, channels, sample_width, frames = _validate_wave_file(path)
        except (OSError, EOFError, wave.Error, ValueError) as error:
            corrupt_files.append(CorruptAudio(path=path, reason=str(error)))
            is_corrupt = True
            sample_rate = channels = sample_width = frames = 0

        try:
            hashes.setdefault(_sha256(path), []).append(path)
        except OSError as error:
            corrupt_files.append(CorruptAudio(path=path, reason=str(error)))
            is_corrupt = True

        relative_path = path.relative_to(root_path)
        if (
            relative_path not in expected_set
            or metadata is None
            or path.parent.name != f"Actor_{metadata.actor_id:02d}"
        ):
            if path not in unexpected_files:
                unexpected_files.append(path)
            continue

        if not is_corrupt:
            records.append(
                AudioRecord(
                    path=path,
                    actor_id=metadata.actor_id,
                    emotion_code=metadata.emotion_code,
                    emotion=metadata.emotion,
                    sample_rate=sample_rate,
                    channels=channels,
                    sample_width=sample_width,
                    frames=frames,
                )
            )

    duplicate_groups = tuple(
        tuple(paths) for paths in hashes.values() if len(paths) > 1
    )
    return DatasetScan(
        records=tuple(records),
        missing_files=missing_files,
        corrupt_files=tuple(corrupt_files),
        duplicate_groups=duplicate_groups,
        unexpected_files=tuple(unexpected_files),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect a local RAVDESS speech-only dataset."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/raw"),
        help="dataset directory containing Actor_01 through Actor_24",
    )
    args = parser.parse_args()

    report = scan_ravdess_dataset(args.root)
    print(f"Dataset root: {args.root}")
    print(f"Expected files: {len(_expected_relative_paths())}")
    print(f"Usable files: {len(report.records)}")
    print(f"Missing files: {len(report.missing_files)}")
    print(f"Corrupted files: {len(report.corrupt_files)}")
    print(f"Duplicate groups: {len(report.duplicate_groups)}")
    print(f"Unexpected WAV files: {len(report.unexpected_files)}")
    if not args.root.is_dir():
        print(
            "Dataset directory not found. Place the RAVDESS speech audio "
            "under data/raw/Actor_01 through data/raw/Actor_24."
        )


if __name__ == "__main__":
    main()
