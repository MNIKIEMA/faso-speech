"""Selective, ASR-gated speech enhancement using ``nvidia/NVIDIA-NemotronLabs-RE-USE``.

Targets only degraded clips (based on noise floor, SNR, or clipping) and verifies each
enhanced WAV against ``aadel4/omniASR-CTC-300M-v2`` before accepting it so neural
denoising never silently smears low-resource phonemes. Original chunk WAVs and
``data/raw_sources/`` are never modified.
"""

from __future__ import annotations

import csv
import math
import sys
import types
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from faso_speech.alignment import (
    DEFAULT_ALIGN_MODEL,
    AlignerBackend,
    DeviceOption,
    EasyAlignerCTCBackend,
    _append_review_note,
    _write_metadata_rows,
    compute_char_similarity,
)
from faso_speech.extraction import read_csv
from faso_speech.io import write_and_rename
from faso_speech.models import RecordStatus
from faso_speech.processing.segment_processed import resolve_path, row_matches_filters

DEFAULT_ENHANCE_MODEL = "nvidia/NVIDIA-NemotronLabs-RE-USE"
DEFAULT_ENHANCE_REVISION = "31f82f2efad1095034492f236e8dac9239ba713b"
DEFAULT_ENHANCE_CONFIG = "recipes/USEMamba_30x1_lr_00002_norm_05_vq_065_nfft_320_hop_40_NRIR_012_pha_0005_com_04_early_001.yaml"
DEFAULT_MAX_SNR_DB = 38.0
DEFAULT_MIN_NOISE_DB = -55.0
DEFAULT_MIN_CLIP_PCT = 0.05
DEFAULT_MAX_SIM_DROP = 0.03
DEFAULT_MAX_LOGP_DROP = 0.35
DEFAULT_ENHANCE_CHUNK_SECONDS = 10.0
DEFAULT_ENHANCE_OVERLAP_SECONDS = 1.0

DEFAULT_ENHANCE_STATUSES = frozenset(
    {
        RecordStatus.CANDIDATE.value,
        RecordStatus.ACCEPTED.value,
    }
)

ENHANCEMENT_REPORT_COLUMNS = [
    "chunk_id",
    "record_id",
    "catalog_id",
    "language",
    "content_type",
    "status",
    "action",
    "reason",
    "snr_before_db",
    "snr_after_db",
    "noise_before_db",
    "noise_after_db",
    "clip_before_pct",
    "sim_before",
    "sim_after",
    "lp_before",
    "lp_after",
    "orig_audio",
    "enhanced_audio",
]


@dataclass(frozen=True)
class AudioQuality:
    """Basic acoustic health statistics computed on 50 ms frames."""

    noise_floor_db: float
    speech_level_db: float
    snr_db: float
    clip_pct: float


class EnhancerBackend(Protocol):
    """Protocol for audio enhancement backends (enables CPU-only unit tests)."""

    def enhance_file(self, input_path: Path, output_path: Path) -> None: ...


def compute_audio_quality(audio_path: Path) -> AudioQuality | None:
    """Compute noise floor (dB), speech level (dB), SNR (dB), and clipping % for a PCM16 WAV."""
    if not audio_path.is_file():
        return None
    try:
        with wave.open(str(audio_path), "rb") as wav_file:
            if wav_file.getsampwidth() != 2:
                return None
            sample_rate = wav_file.getframerate()
            raw = wav_file.readframes(wav_file.getnframes())
    except (OSError, wave.Error):
        return None
    if not raw or sample_rate <= 0:
        return None

    import numpy as np

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    hop = max(1, round(sample_rate * 0.05))
    num_frames = len(samples) // hop
    if num_frames < 2:
        rms = float(np.sqrt(np.mean(samples**2) + 1e-12))
        level_db = 20.0 * math.log10(rms + 1e-9)
        clip_pct = float(np.mean(np.abs(samples) >= 0.99)) * 100.0
        return AudioQuality(level_db, level_db, 0.0, clip_pct)

    frames = samples[: num_frames * hop].reshape(num_frames, hop)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    noise_rms = float(np.percentile(frame_rms, 10))
    speech_rms = float(np.percentile(frame_rms, 90))
    noise_db = 20.0 * math.log10(noise_rms + 1e-9)
    speech_db = 20.0 * math.log10(speech_rms + 1e-9)
    snr_db = speech_db - noise_db
    clip_pct = float(np.mean(np.abs(samples) >= 0.99)) * 100.0
    return AudioQuality(
        noise_floor_db=noise_db,
        speech_level_db=speech_db,
        snr_db=snr_db,
        clip_pct=clip_pct,
    )


def needs_enhancement(
    quality: AudioQuality,
    *,
    max_snr_db: float = DEFAULT_MAX_SNR_DB,
    min_noise_db: float = DEFAULT_MIN_NOISE_DB,
    min_clip_pct: float = DEFAULT_MIN_CLIP_PCT,
) -> tuple[bool, str]:
    """Return ``(True, reason)`` when a clip's acoustic stats warrant enhancement."""
    reasons: list[str] = []
    if quality.snr_db <= max_snr_db:
        reasons.append("low_snr")
    if quality.noise_floor_db >= min_noise_db:
        reasons.append("high_noise_floor")
    if quality.clip_pct >= min_clip_pct:
        reasons.append("clipping")
    return (bool(reasons), "|".join(reasons))


def should_keep_enhanced(
    sim_before: float,
    sim_after: float,
    lp_before: float,
    lp_after: float,
    *,
    max_sim_drop: float = DEFAULT_MAX_SIM_DROP,
    max_logp_drop: float = DEFAULT_MAX_LOGP_DROP,
) -> tuple[bool, str]:
    """Accept enhanced audio only when ASR similarity and CTC log-prob do not degrade."""
    reasons: list[str] = []
    if sim_after < sim_before - max_sim_drop:
        reasons.append("sim_drop")
    if lp_after < lp_before - max_logp_drop:
        reasons.append("logp_drop")
    if reasons:
        return (False, "|".join(reasons))
    return (True, "asr_ok")


def _build_mamba_fallback_module() -> types.ModuleType:
    """Build a ``mamba_ssm``-compatible Mamba-1 module accelerated with Triton on CUDA."""
    import torch  # ty: ignore[import-not-found]
    import torch.nn.functional as F  # ty: ignore[import-not-found]
    from torch import nn  # ty: ignore[import-not-found]

    triton_scan_fn = _load_triton_selective_scan()

    class FallbackMamba(nn.Module):
        def __init__(
            self,
            d_model: int,
            d_state: int = 16,
            d_conv: int = 4,
            expand: int = 2,
            dt_rank: int | str = "auto",
            bias: bool = False,
            conv_bias: bool = True,
            **_kwargs: Any,
        ) -> None:
            super().__init__()
            self.d_model = d_model
            self.d_state = d_state
            self.d_conv = d_conv
            self.expand = expand
            self.d_inner = int(expand * d_model)
            self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else int(dt_rank)

            self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)
            self.conv1d = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                bias=conv_bias,
                kernel_size=d_conv,
                groups=self.d_inner,
                padding=d_conv - 1,
            )
            self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
            self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
            self.A_log = nn.Parameter(torch.empty(self.d_inner, self.d_state))
            self.D = nn.Parameter(torch.ones(self.d_inner))
            self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

        def forward(self, hidden_states: Any) -> Any:
            batch_size, seq_len, _ = hidden_states.shape
            x, z = self.in_proj(hidden_states).chunk(2, dim=-1)
            x = F.silu(self.conv1d(x.transpose(1, 2))[..., :seq_len]).transpose(1, 2)
            dt, b_proj, c_proj = torch.split(
                self.x_proj(x),
                [self.dt_rank, self.d_state, self.d_state],
                dim=-1,
            )
            dt = F.softplus(self.dt_proj(dt))
            a_mat = -torch.exp(self.A_log.float())

            if triton_scan_fn is not None and hidden_states.is_cuda:
                y = triton_scan_fn(
                    x.contiguous(),
                    dt.contiguous(),
                    a_mat.contiguous(),
                    b_proj.contiguous(),
                    c_proj.contiguous(),
                    self.D.float().contiguous(),
                )
            else:
                x_f = x.float()
                dt_f = dt.float()
                b_f = b_proj.float()
                c_f = c_proj.float()
                d_f = self.D.float()
                a_exp = a_mat.unsqueeze(0)
                h = torch.zeros(
                    batch_size,
                    self.d_inner,
                    self.d_state,
                    device=hidden_states.device,
                    dtype=torch.float32,
                )
                ys = []
                for step in range(seq_len):
                    dt_t = dt_f[:, step].unsqueeze(-1)
                    d_a = torch.exp(dt_t * a_exp)
                    d_bx = (dt_f[:, step] * x_f[:, step]).unsqueeze(-1) * b_f[:, step].unsqueeze(1)
                    h = d_a * h + d_bx
                    ys.append((h * c_f[:, step].unsqueeze(1)).sum(dim=-1))
                y = torch.stack(ys, dim=1) + x_f * d_f.view(1, 1, self.d_inner)

            return self.out_proj(y.to(hidden_states.dtype) * F.silu(z))

    mod = types.ModuleType("mamba_ssm")
    mod.Mamba = FallbackMamba  # ty: ignore[missing-attribute]
    return mod


def _load_triton_selective_scan() -> Any:
    """Return a Triton-accelerated Mamba-1 selective scan callable, or None if unavailable."""
    try:
        import torch  # ty: ignore[import-not-found]
        import triton  # ty: ignore[import-not-found]
        import triton.language as tl  # ty: ignore[import-not-found]
    except ImportError:
        return None

    @triton.jit
    def _selective_scan_fwd_kernel(
        x_ptr,
        dt_ptr,
        a_ptr,
        b_ptr,
        c_ptr,
        d_ptr,
        y_ptr,
        seq_len,
        stride_xb,
        stride_xl,
        stride_xd,
        stride_dtb,
        stride_dtl,
        stride_dtd,
        stride_ad,
        stride_an,
        stride_bb,
        stride_bl,
        stride_bn,
        stride_cb,
        stride_cl,
        stride_cn,
        stride_yb,
        stride_yl,
        stride_yd,
        D_INNER: tl.constexpr,
        D_STATE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        offs_n = tl.arange(0, D_STATE)
        mask_d = offs_d < D_INNER

        a_tile = tl.load(
            a_ptr + offs_d[:, None] * stride_ad + offs_n[None, :] * stride_an,
            mask=mask_d[:, None],
            other=0.0,
        )
        d_val = tl.load(d_ptr + offs_d, mask=mask_d, other=0.0)
        h = tl.zeros((BLOCK_D, D_STATE), dtype=tl.float32)

        x_base = x_ptr + pid_b * stride_xb + offs_d * stride_xd
        dt_base = dt_ptr + pid_b * stride_dtb + offs_d * stride_dtd
        b_base = b_ptr + pid_b * stride_bb + offs_n * stride_bn
        c_base = c_ptr + pid_b * stride_cb + offs_n * stride_cn
        y_base = y_ptr + pid_b * stride_yb + offs_d * stride_yd

        for step in range(seq_len):
            x_t = tl.load(x_base + step * stride_xl, mask=mask_d, other=0.0).to(tl.float32)
            dt_t = tl.load(dt_base + step * stride_dtl, mask=mask_d, other=0.0).to(tl.float32)
            b_t = tl.load(b_base + step * stride_bl).to(tl.float32)
            c_t = tl.load(c_base + step * stride_cl).to(tl.float32)
            h = tl.exp(dt_t[:, None] * a_tile) * h + (dt_t * x_t)[:, None] * b_t[None, :]
            y_t = tl.sum(h * c_t[None, :], axis=1) + x_t * d_val
            tl.store(y_base + step * stride_yl, y_t, mask=mask_d)

    def _run(x: Any, dt: Any, a_mat: Any, b_proj: Any, c_proj: Any, d_vec: Any) -> Any:
        batch_size, seq_len, d_inner = x.shape
        d_state = a_mat.shape[1]
        y = torch.empty((batch_size, seq_len, d_inner), device=x.device, dtype=torch.float32)
        block_d = 32
        grid = (batch_size, triton.cdiv(d_inner, block_d))
        _selective_scan_fwd_kernel[grid](
            x,
            dt,
            a_mat,
            b_proj,
            c_proj,
            d_vec,
            y,
            seq_len,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            dt.stride(0),
            dt.stride(1),
            dt.stride(2),
            a_mat.stride(0),
            a_mat.stride(1),
            b_proj.stride(0),
            b_proj.stride(1),
            b_proj.stride(2),
            c_proj.stride(0),
            c_proj.stride(1),
            c_proj.stride(2),
            y.stride(0),
            y.stride(1),
            y.stride(2),
            D_INNER=d_inner,
            D_STATE=d_state,
            BLOCK_D=block_d,
        )
        return y

    return _run


def _make_even(value: float) -> int:
    rounded = round(value)
    return rounded if rounded % 2 == 0 else rounded + 1


class ReuseEnhancerBackend:
    """Speech enhancer backed by ``nvidia/NVIDIA-NemotronLabs-RE-USE``."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_ENHANCE_MODEL,
        revision: str | None = None,
        device: DeviceOption = "auto",
    ) -> None:
        try:
            import soundfile as sf
            import torch  # ty: ignore[import-not-found]
            import torch.nn.functional as F  # ty: ignore[import-not-found]
            from huggingface_hub import snapshot_download
            from safetensors.torch import load_file  # ty: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Speech enhancement requires the optional 'align' dependencies. "
                "Install them with: uv sync --extra align"
            ) from exc

        self._sf = sf
        self._torch = torch
        self._F = F

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for enhancement, but no CUDA device is available.")
        else:
            self.device = torch.device(device)

        if "mamba_ssm" not in sys.modules:
            try:
                import mamba_ssm  # ty: ignore[import-not-found]  # noqa: F401
            except ImportError:
                sys.modules["mamba_ssm"] = _build_mamba_fallback_module()

        resolved_revision = (
            revision
            if revision is not None
            else (DEFAULT_ENHANCE_REVISION if model_id == DEFAULT_ENHANCE_MODEL else None)
        )
        repo_dir = Path(
            snapshot_download(
                model_id,
                revision=resolved_revision,
                allow_patterns=[
                    "config.json",
                    "model.safetensors",
                    "models/*.py",
                    "utils/*.py",
                    "recipes/*.yaml",
                ],
            )
        )
        if str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))

        from models.generator_SEMamba_time_d4 import SEMamba  # ty: ignore[import-not-found]
        from models.stfts import (  # ty: ignore[import-not-found]
            mag_phase_istft,
            mag_phase_stft,
        )
        from utils.util import (  # ty: ignore[import-not-found]
            load_config,
            pad_or_trim_to_match,
        )

        self._mag_phase_stft = mag_phase_stft
        self._mag_phase_istft = mag_phase_istft
        self._pad_or_trim = pad_or_trim_to_match

        self.cfg = load_config(str(repo_dir / DEFAULT_ENHANCE_CONFIG))
        self.model = SEMamba(self.cfg).to(self.device)
        self.model.load_state_dict(load_file(str(repo_dir / "model.safetensors")), strict=True)
        self.model.eval()

    def _enhance_waveform(self, audio: Any, sr: int) -> Any:
        torch = self._torch
        F = self._F
        stft_cfg = self.cfg["stft_cfg"]
        base_sr = stft_cfg["sampling_rate"]
        n_fft_s = _make_even(stft_cfg["n_fft"] * sr // base_sr)
        hop_s = _make_even(stft_cfg["hop_size"] * sr // base_sr)
        win_s = _make_even(stft_cfg["win_size"] * sr // base_sr)
        compress_factor = self.cfg["model_cfg"]["compress_factor"]

        noisy_wav = torch.from_numpy(audio).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            noisy_mag, noisy_pha, _ = self._mag_phase_stft(
                noisy_wav,
                n_fft=n_fft_s,
                hop_size=hop_s,
                win_size=win_s,
                compress_factor=compress_factor,
                center=True,
                addeps=False,
            )
            amp_g, pha_g, _ = self.model(noisy_mag, noisy_pha)
            mag = torch.expm1(F.relu(amp_g))
            zero_portion = torch.sum(mag == 0, 1) / mag.shape[1]
            amp_g[:, :, (zero_portion > 0.5)[0]] = 0
            audio_g = self._mag_phase_istft(
                amp_g,
                pha_g,
                n_fft_s,
                hop_s,
                win_s,
                compress_factor,
            )
            audio_g = self._pad_or_trim(noisy_wav.detach(), audio_g, pad_value=1e-8)
        return audio_g[0].cpu().numpy()

    def enhance_file(self, input_path: Path, output_path: Path) -> None:
        import numpy as np

        audio, sr = self._sf.read(str(input_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        chunk_samples = round(DEFAULT_ENHANCE_CHUNK_SECONDS * sr)
        overlap_samples = round(DEFAULT_ENHANCE_OVERLAP_SECONDS * sr)
        if len(audio) <= chunk_samples:
            enhanced_np = self._enhance_waveform(audio, sr)
        else:
            enhanced_np = _enhance_chunked_overlap_add(
                audio,
                chunk_samples=chunk_samples,
                overlap_samples=overlap_samples,
                enhance_fn=lambda seg: self._enhance_waveform(seg, sr),
            )
            if self.device.type == "cuda":
                self._torch.cuda.empty_cache()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        enhanced_np = np.clip(enhanced_np, -1.0, 1.0)
        tmp_path = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
        self._sf.write(str(tmp_path), enhanced_np, sr, subtype="PCM_16")
        tmp_path.replace(output_path)


def _enhance_chunked_overlap_add(
    audio: Any,
    *,
    chunk_samples: int,
    overlap_samples: int,
    enhance_fn: Any,
) -> Any:
    """Enhance long waveforms in overlapping windows with linear crossfade (avoids GPU OOM)."""
    import numpy as np

    total = len(audio)
    if total <= chunk_samples:
        return enhance_fn(audio)

    step = max(1, chunk_samples - overlap_samples)
    out = np.zeros(total, dtype=np.float32)
    weight = np.zeros(total, dtype=np.float32)

    offset = 0
    while offset < total:
        end = min(total, offset + chunk_samples)
        segment = audio[offset:end]
        enhanced = enhance_fn(segment)
        seg_len = len(enhanced)
        win = np.ones(seg_len, dtype=np.float32)
        fade_in = min(overlap_samples, seg_len) if offset > 0 else 0
        fade_out = min(overlap_samples, seg_len) if end < total else 0
        if fade_in > 0:
            win[:fade_in] = np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
        if fade_out > 0:
            win[seg_len - fade_out :] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
        out[offset : offset + seg_len] += enhanced * win
        weight[offset : offset + seg_len] += win
        if end >= total:
            break
        offset += step

    return out / np.maximum(weight, 1e-8)


def write_enhancement_report(path: Path, rows: list[dict[str, str]]) -> None:
    """Atomically write the selective enhancement report CSV."""
    with write_and_rename(path, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=ENHANCEMENT_REPORT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def enhance_metadata(
    *,
    metadata_path: Path,
    report_path: Path,
    output_dir: Path | None = None,
    enhance_model_id: str = DEFAULT_ENHANCE_MODEL,
    align_model_id: str = DEFAULT_ALIGN_MODEL,
    device: DeviceOption = "auto",
    languages: set[str] | None = None,
    content_types: set[str] | None = None,
    catalog_ids: set[str] | None = None,
    record_ids: set[str] | None = None,
    statuses: set[str] | None = None,
    max_snr_db: float = DEFAULT_MAX_SNR_DB,
    min_noise_db: float = DEFAULT_MIN_NOISE_DB,
    min_clip_pct: float = DEFAULT_MIN_CLIP_PCT,
    force_all: bool = False,
    verify_asr: bool = True,
    max_sim_drop: float = DEFAULT_MAX_SIM_DROP,
    max_logp_drop: float = DEFAULT_MAX_LOGP_DROP,
    apply_metadata: bool = False,
    refresh: bool = False,
    limit: int = 0,
    dry_run: bool = False,
    enhancer: EnhancerBackend | None = None,
    verifier: AlignerBackend | None = None,
) -> dict[str, int]:
    """Selectively enhance noisy clips and gate promotions with CTC ASR similarity."""
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    allowed_statuses = statuses if statuses is not None else set(DEFAULT_ENHANCE_STATUSES)
    resolved_output_dir = output_dir or metadata_path.parent

    with metadata_path.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        fieldnames = list(reader.fieldnames or [])
    all_rows = read_csv(metadata_path)

    stats: dict[str, int] = {
        "matched": 0,
        "skipped_clean": 0,
        "skipped_missing": 0,
        "candidates": 0,
        "enhanced_kept": 0,
        "rejected_asr_drop": 0,
        "metadata_updated": 0,
        "stale_segments_removed": 0,
    }

    # Phase 1: Filter & acoustic screening (CPU-only, fast).
    screened: list[tuple[int, dict[str, str], Path, AudioQuality, str]] = []
    report_rows: list[dict[str, str]] = []

    for index, row in enumerate(all_rows):
        if not row_matches_filters(
            row,
            languages=languages or set(),
            content_types=content_types or set(),
        ):
            continue
        if catalog_ids and row.get("catalog_id", "").strip() not in catalog_ids:
            continue
        if record_ids and row.get("record_id", "").strip() not in record_ids:
            continue
        if allowed_statuses and row.get("status", "").strip() not in allowed_statuses:
            continue

        stats["matched"] += 1
        audio_path = resolve_path(row.get("chunk_audio", ""), base_dir=metadata_path.parent)
        quality = compute_audio_quality(audio_path)
        if quality is None:
            stats["skipped_missing"] += 1
            continue

        should_run, trigger = needs_enhancement(
            quality,
            max_snr_db=max_snr_db,
            min_noise_db=min_noise_db,
            min_clip_pct=min_clip_pct,
        )
        if not force_all and not should_run:
            stats["skipped_clean"] += 1
            report_rows.append(
                {
                    "chunk_id": row.get("chunk_id", ""),
                    "record_id": row.get("record_id", ""),
                    "catalog_id": row.get("catalog_id", ""),
                    "language": row.get("language", ""),
                    "content_type": row.get("content_type", ""),
                    "status": row.get("status", ""),
                    "action": "skipped_clean",
                    "reason": "above_quality_threshold",
                    "snr_before_db": f"{quality.snr_db:.2f}",
                    "snr_after_db": "",
                    "noise_before_db": f"{quality.noise_floor_db:.2f}",
                    "noise_after_db": "",
                    "clip_before_pct": f"{quality.clip_pct:.3f}",
                    "sim_before": "",
                    "sim_after": "",
                    "lp_before": "",
                    "lp_after": "",
                    "orig_audio": str(audio_path),
                    "enhanced_audio": "",
                }
            )
            continue

        if limit and len(screened) >= limit:
            continue
        screened.append((index, row, audio_path, quality, trigger or "forced"))

    stats["candidates"] = len(screened)
    if dry_run:
        return stats

    if not screened:
        write_enhancement_report(report_path, report_rows)
        return stats

    # Phase 2: Enhance candidate clips (reuse existing files unless --refresh, then release VRAM).
    se_backend: EnhancerBackend | None = None
    enhanced_entries: list[
        tuple[int, dict[str, str], Path, Path, AudioQuality, AudioQuality | None, str]
    ] = []
    for index, row, audio_path, qual_before, trigger in screened:
        chunk_id = row.get("chunk_id", "").strip()
        language = row.get("language", "").strip() or "unknown_language"
        content_type = row.get("content_type", "").strip() or "unknown_content"
        enh_path = (
            resolved_output_dir
            / language
            / content_type
            / "enhanced_chunks"
            / "chunks"
            / f"{chunk_id}.wav"
        )
        if refresh or not enh_path.is_file():
            if se_backend is None:
                se_backend = enhancer or ReuseEnhancerBackend(
                    model_id=enhance_model_id,
                    device=device,
                )
            se_backend.enhance_file(audio_path, enh_path)
        qual_after = compute_audio_quality(enh_path)
        enhanced_entries.append(
            (index, row, audio_path, enh_path, qual_before, qual_after, trigger)
        )

    if enhancer is None and se_backend is not None:
        del se_backend
        try:
            import torch  # ty: ignore[import-not-found]

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    # Phase 3: Optional ASR phoneme-preservation gate.
    asr_backend: AlignerBackend | None = None
    if verify_asr:
        asr_backend = verifier or EasyAlignerCTCBackend(
            model_id=align_model_id,
            device=device,
        )

    updated_rows = [dict(row) for row in all_rows]
    for index, row, audio_path, enh_path, qual_before, qual_after, trigger in enhanced_entries:
        chunk_id = row.get("chunk_id", "").strip()
        language = row.get("language", "").strip() or "unknown_language"
        content_type = row.get("content_type", "").strip() or "unknown_content"
        text = row.get("text", "")

        sim_b_str = sim_a_str = lp_b_str = lp_a_str = ""
        keep = True
        gate_reason = "no_asr_gate"

        if asr_backend is not None:
            b_res = asr_backend.align_audio(audio_path, [text], use_wildcards=False)[0]
            a_res = asr_backend.align_audio(enh_path, [text], use_wildcards=False)[0]
            sim_b = compute_char_similarity(text, b_res.greedy_text)
            sim_a = compute_char_similarity(text, a_res.greedy_text)
            lp_b = b_res.mean_log_prob if b_res.mean_log_prob is not None else -99.0
            lp_a = a_res.mean_log_prob if a_res.mean_log_prob is not None else -99.0
            sim_b_str = f"{sim_b:.3f}"
            sim_a_str = f"{sim_a:.3f}"
            lp_b_str = f"{lp_b:.3f}"
            lp_a_str = f"{lp_a:.3f}"
            keep, gate_reason = should_keep_enhanced(
                sim_b,
                sim_a,
                lp_b,
                lp_a,
                max_sim_drop=max_sim_drop,
                max_logp_drop=max_logp_drop,
            )

        if keep:
            stats["enhanced_kept"] += 1
            action = "enhanced_kept"
            if apply_metadata:
                out = updated_rows[index]
                out["chunk_audio"] = str(enh_path)
                snr_after_txt = f"{qual_after.snr_db:.1f}" if qual_after else "?"
                note = f"enhanced:reuse(snr={qual_before.snr_db:.1f}->{snr_after_txt}dB"
                if sim_b_str and sim_a_str:
                    note += f",sim={sim_b_str}->{sim_a_str}"
                note += ")"
                out["review_note"] = _append_review_note(out.get("review_note", ""), note)
                stats["metadata_updated"] += 1

                stale_seg = (
                    resolved_output_dir
                    / language
                    / content_type
                    / "segments"
                    / f"{chunk_id}.segments.csv"
                )
                if stale_seg.is_file():
                    stale_seg.unlink()
                    stats["stale_segments_removed"] += 1
        else:
            stats["rejected_asr_drop"] += 1
            action = "rejected_asr_drop"
            if enh_path.is_file():
                enh_path.unlink()

        report_rows.append(
            {
                "chunk_id": chunk_id,
                "record_id": row.get("record_id", ""),
                "catalog_id": row.get("catalog_id", ""),
                "language": language,
                "content_type": content_type,
                "status": row.get("status", ""),
                "action": action,
                "reason": f"{trigger};{gate_reason}",
                "snr_before_db": f"{qual_before.snr_db:.2f}",
                "snr_after_db": f"{qual_after.snr_db:.2f}" if qual_after else "",
                "noise_before_db": f"{qual_before.noise_floor_db:.2f}",
                "noise_after_db": f"{qual_after.noise_floor_db:.2f}" if qual_after else "",
                "clip_before_pct": f"{qual_before.clip_pct:.3f}",
                "sim_before": sim_b_str,
                "sim_after": sim_a_str,
                "lp_before": lp_b_str,
                "lp_after": lp_a_str,
                "orig_audio": str(audio_path),
                "enhanced_audio": str(enh_path) if keep else "",
            }
        )

    write_enhancement_report(report_path, report_rows)
    if apply_metadata and stats["metadata_updated"] > 0:
        _write_metadata_rows(metadata_path, fieldnames, updated_rows)

    return stats
