from __future__ import annotations

import subprocess
from pathlib import Path

from faso_speech.audio import cut_audio


def test_cut_audio_uses_output_seek_after_input(monkeypatch, tmp_path: Path):
    calls: list[tuple[list[str], bool]] = []

    def fake_run(command: list[str], *, check: bool = False) -> subprocess.CompletedProcess[str]:
        calls.append((command, check))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)

    input_audio = tmp_path / "source.mp3"
    output_audio = tmp_path / "nested" / "clip.wav"

    cut_audio(input_audio, output_audio, start=50.68, end=58.93)

    assert output_audio.parent.is_dir()
    assert len(calls) == 1
    command, check = calls[0]
    assert check is True
    assert command.index("-i") < command.index("-ss")
    assert command == [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_audio),
        "-ss",
        "50.68",
        "-t",
        str(58.93 - 50.68),
        "-ac",
        "1",
        "-ar",
        "16000",
        str(output_audio),
    ]


def test_cut_audio_padding_and_mp3_options(monkeypatch, tmp_path: Path):
    calls: list[list[str]] = []

    def fake_run(command: list[str], *, check: bool = False) -> subprocess.CompletedProcess[str]:
        assert check is True
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)

    input_audio = tmp_path / "source.mp3"
    output_audio = tmp_path / "clip.mp3"

    cut_audio(
        input_audio,
        output_audio,
        start=0.1,
        end=2.5,
        audio_format="mp3",
        start_padding=0.5,
        end_padding=0.25,
    )

    assert len(calls) == 1
    command = calls[0]
    assert command.index("-i") < command.index("-ss")
    assert command[command.index("-ss") + 1] == "0.0"
    assert command[command.index("-t") + 1] == "2.75"
    assert ["-c:a", "libmp3lame", "-q:a", "2"] == command[-5:-1]
    assert command[-1] == str(output_audio)
