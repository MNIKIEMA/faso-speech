from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from faso_speech.alignment import (
    DEFAULT_ALIGN_MODEL,
    DEFAULT_MAX_DRIFT,
    DEFAULT_MIN_IOU,
    DEFAULT_MIN_LOG_PROB,
    DEFAULT_MIN_SIMILARITY,
    DEFAULT_REALIGN_END_PADDING,
    DEFAULT_REALIGN_MAX_DURATION,
    DEFAULT_REALIGN_MIN_DURATION,
    DEFAULT_REALIGN_MIN_LOG_PROB,
    DEFAULT_REALIGN_MIN_SIMILARITY,
    DEFAULT_REALIGN_START_PADDING,
    DEFAULT_RECORD_PADDING,
    DEFAULT_WINDOW_SECONDS,
    AlignMode,
    align_metadata,
    realign_from_report,
)
from faso_speech.archive import archive_entries
from faso_speech.catalog import list_entries
from faso_speech.enhancement import (
    DEFAULT_ENHANCE_MODEL,
    DEFAULT_MAX_LOGP_DROP,
    DEFAULT_MAX_SIM_DROP,
    DEFAULT_MAX_SNR_DB,
    DEFAULT_MIN_CLIP_PCT,
    DEFAULT_MIN_NOISE_DB,
    enhance_metadata,
)
from faso_speech.extraction import extract_timed
from faso_speech.processing.segment import DeviceOption
from faso_speech.processing.segment_processed import segment_processed_tree
from faso_speech.review_ui import run_review_ui
from faso_speech.status import summarize_index

app = typer.Typer(help="Build reproducible Burkina Faso speech datasets.")
catalog_app = typer.Typer(help="Inspect source catalog entries.")
extract_app = typer.Typer(help="Extract candidate chunks from archived data.")
preprocess_app = typer.Typer(help="Prepare chunks and metadata for training/upload.")
app.add_typer(catalog_app, name="catalog")
app.add_typer(extract_app, name="extract")
app.add_typer(preprocess_app, name="preprocess")


@catalog_app.command("list")
def catalog_list(
    filter_expr: Annotated[str, typer.Option("--filter")] = "",
) -> None:
    for entry in list_entries(filter_expr=filter_expr):
        typer.echo(
            f"{entry.id}\t{entry.language}\t{entry.content_type}\t"
            f"{entry.source_site}\tpriority={entry.priority}"
        )


@app.command()
def archive(
    output_dir: Annotated[Path, typer.Option("--output-dir")] = Path("data/raw_sources"),
    catalog_id: Annotated[str, typer.Option("--catalog-id")] = "",
    filter_expr: Annotated[str, typer.Option("--filter")] = "",
    refresh: bool = False,
    no_audio: Annotated[bool, typer.Option("--no-audio")] = False,
    dry_run: bool = False,
    max_pages: Annotated[int, typer.Option("--max-pages")] = 0,
    save_source_html: bool = False,
) -> None:
    archived, failed = archive_entries(
        output_dir=output_dir,
        catalog_id=catalog_id,
        filter_expr=filter_expr,
        refresh=refresh,
        download_audio=not no_audio,
        dry_run=dry_run,
        max_pages=max_pages,
        save_source_html=save_source_html,
    )
    typer.echo(f"archived={archived} failed={failed}")


@extract_app.command("timed")
def extract_timed_command(
    input_index: Annotated[Path, typer.Option("--input-index")],
    output_dir: Annotated[Path, typer.Option("--output-dir")] = Path("data/processed"),
    catalog_id: Annotated[str, typer.Option("--catalog-id")] = "",
    filter_expr: Annotated[str, typer.Option("--filter")] = "",
    audio_format: Annotated[str, typer.Option("--audio-format")] = "wav",
    start_padding: float = 0.0,
    end_padding: float = 0.0,
    dry_run: bool = False,
    skip_existing_audio: Annotated[
        bool,
        typer.Option(
            "--skip-existing-audio",
            help="Reuse already-cut chunk audio files while refreshing text and metadata.csv.",
        ),
    ] = False,
) -> None:
    count = extract_timed(
        input_index=input_index,
        output_dir=output_dir,
        catalog_id=catalog_id,
        filter_expr=filter_expr,
        audio_format=audio_format,
        start_padding=start_padding,
        end_padding=end_padding,
        dry_run=dry_run,
        skip_existing_audio=skip_existing_audio,
    )
    typer.echo(f"candidate_chunks={count}")


@extract_app.command("untimed")
def extract_untimed() -> None:
    typer.echo("extract untimed is not implemented yet")


@preprocess_app.command("segments")
def preprocess_segments(
    input_dir: Annotated[Path, typer.Option("--input-dir")] = Path("data/processed"),
    metadata: Annotated[Path | None, typer.Option("--metadata")] = None,
    language: Annotated[list[str] | None, typer.Option("--language")] = None,
    content_type: Annotated[list[str] | None, typer.Option("--content-type")] = None,
    refresh: bool = False,
    dry_run: bool = False,
    limit: int = 0,
    min_duration: float = 0.72,
    log: Annotated[Path | None, typer.Option("--log")] = None,
    device: Annotated[
        DeviceOption,
        typer.Option("--device", help="Execution device for OnnxSpeechSegmenter: auto, cpu, cuda."),
    ] = "auto",
) -> None:
    count = segment_processed_tree(
        input_dir,
        metadata_path=metadata,
        languages=set(language or []),
        content_types=set(content_type or []),
        refresh=refresh,
        dry_run=dry_run,
        limit=limit,
        min_duration=min_duration,
        log_path=log,
        device=device,
    )
    typer.echo(f"segmentation_jobs={count}")


@preprocess_app.command("merge-short")
def preprocess_merge_short(
    input_metadata: Annotated[Path, typer.Option("--input-metadata")] = Path(
        "data/processed/metadata.csv"
    ),
    output_metadata: Annotated[Path, typer.Option("--output-metadata")] = Path(
        "data/processed/metadata_merged.csv"
    ),
    output_dir: Annotated[Path, typer.Option("--output-dir")] = Path("data/processed"),
    report: Annotated[Path | None, typer.Option("--report")] = Path(
        "data/processed/merge_report.csv"
    ),
    language: Annotated[list[str] | None, typer.Option("--language")] = None,
    content_type: Annotated[list[str] | None, typer.Option("--content-type")] = None,
    min_duration: float = 1.5,
    max_gap: float = 0.5,
    max_duration: float = 30.0,
    broken_max: float = 0.1,
    audio_format: Annotated[str, typer.Option("--audio-format")] = "wav",
    dry_run: bool = False,
    discard_reviews: Annotated[
        bool,
        typer.Option(
            "--discard-reviews",
            help="Ignore statuses and notes already saved in --output-metadata.",
        ),
    ] = False,
) -> None:
    """Merge chunks shorter than --min-duration with their neighbours.

    Reviewer statuses and notes already in --output-metadata are kept for every
    chunk whose chunk_id is unchanged, unless --discard-reviews is given.
    """
    from faso_speech.merging import merge_short_chunks

    stats = merge_short_chunks(
        input_metadata=input_metadata,
        output_metadata=output_metadata,
        output_dir=output_dir,
        report_path=report,
        min_duration=min_duration,
        max_gap=max_gap,
        max_duration=max_duration,
        broken_max=broken_max,
        languages=set(language or []),
        content_types=set(content_type or []),
        audio_format=audio_format,
        dry_run=dry_run,
        discard_reviews=discard_reviews,
    )
    typer.echo(" ".join(f"{key}={value}" for key, value in stats.items()))


@preprocess_app.command("align")
def preprocess_align(
    metadata: Annotated[
        Path,
        typer.Option("--metadata", help="Metadata CSV to audit/align."),
    ] = Path("data/processed/metadata_merged.csv"),
    report: Annotated[
        Path,
        typer.Option("--report", help="Output CSV path for alignment and drift metrics."),
    ] = Path("data/processed/alignment_report.csv"),
    mode: Annotated[
        AlignMode,
        typer.Option(
            "--mode",
            help="Align full archived recordings ('record') or individual chunk WAVs ('chunk').",
        ),
    ] = "record",
    model: Annotated[
        str,
        typer.Option("--model", help="Hugging Face Wav2Vec2 CTC model ID."),
    ] = DEFAULT_ALIGN_MODEL,
    device: Annotated[
        DeviceOption,
        typer.Option("--device", help="Execution device: auto, cpu, cuda."),
    ] = "auto",
    language: Annotated[list[str] | None, typer.Option("--language")] = None,
    content_type: Annotated[list[str] | None, typer.Option("--content-type")] = None,
    record_id: Annotated[
        list[str] | None,
        typer.Option("--record-id", help="Only align rows from this record_id (repeatable)."),
    ] = None,
    status: Annotated[
        list[str] | None,
        typer.Option("--status", help="Only align rows with this metadata status (repeatable)."),
    ] = None,
    only_zero_speech: Annotated[
        bool,
        typer.Option(
            "--only-zero-speech",
            help="Only target chunks whose .segments.csv has no detected speech.",
        ),
    ] = False,
    segments_dir: Annotated[
        Path | None,
        typer.Option("--segments-dir", help="Processed tree containing segments/ CSVs."),
    ] = None,
    record_padding: Annotated[
        float,
        typer.Option(
            "--record-padding",
            help="Seconds of audio margin before/after record span in record mode.",
        ),
    ] = DEFAULT_RECORD_PADDING,
    window_seconds: Annotated[
        float,
        typer.Option("--window-seconds", help="Inference window size in seconds."),
    ] = DEFAULT_WINDOW_SECONDS,
    max_drift: Annotated[
        float,
        typer.Option(
            "--max-drift",
            help="Flag timing_shift when aligned speech spills outside chunk by >= value.",
        ),
    ] = DEFAULT_MAX_DRIFT,
    min_iou: Annotated[
        float,
        typer.Option("--min-iou", help="Flag in_bounds_margin when temporal IoU < value."),
    ] = DEFAULT_MIN_IOU,
    min_log_prob: Annotated[
        float,
        typer.Option("--min-log-prob", help="Flag low_score when mean log prob < value."),
    ] = DEFAULT_MIN_LOG_PROB,
    min_similarity: Annotated[
        float,
        typer.Option("--min-similarity", help="Flag low_similarity when greedy ASR ratio < value."),
    ] = DEFAULT_MIN_SIMILARITY,
    wildcards: Annotated[
        bool | None,
        typer.Option(
            "--wildcards/--no-wildcards",
            help="Enable leading/trailing CTC wildcards (defaults to on in record mode, off in chunk mode).",
        ),
    ] = None,
    flag_metadata: Annotated[
        bool,
        typer.Option(
            "--flag-metadata",
            help="Update candidate rows with drift flags in --metadata (preserves existing reviews).",
        ),
    ] = False,
    limit: Annotated[
        int,
        typer.Option("--limit", help="Maximum records (record mode) or chunks (chunk mode)."),
    ] = 0,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Count matched records/chunks without loading the model."),
    ] = False,
) -> None:
    """Run CTC forced alignment (easyaligner + omniASR) to detect timing drifts."""
    stats = align_metadata(
        metadata_path=metadata,
        report_path=report,
        mode=mode,
        model_id=model,
        device=device,
        languages=set(language or []),
        content_types=set(content_type or []),
        record_ids=set(record_id or []),
        statuses=set(status or []),
        only_zero_speech=only_zero_speech,
        segments_dir=segments_dir,
        record_padding=record_padding,
        window_seconds=window_seconds,
        max_drift=max_drift,
        min_iou=min_iou,
        min_log_prob=min_log_prob,
        min_similarity=min_similarity,
        wildcards=wildcards,
        flag_metadata=flag_metadata,
        limit=limit,
        dry_run=dry_run,
    )
    typer.echo(" ".join(f"{key}={value}" for key, value in stats.items()))


@preprocess_app.command("realign")
def preprocess_realign(
    metadata: Annotated[
        Path,
        typer.Option("--metadata", help="Metadata CSV to update with re-cut chunks."),
    ] = Path("data/processed/metadata_merged.csv"),
    alignment_report: Annotated[
        Path,
        typer.Option(
            "--alignment-report", help="Alignment report CSV produced by preprocess align."
        ),
    ] = Path("data/processed/alignment_report.csv"),
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Processed tree root for realigned_chunks/."),
    ] = None,
    realign_report: Annotated[
        Path | None,
        typer.Option("--report", help="Output CSV summarizing re-cut clips."),
    ] = None,
    status: Annotated[
        list[str] | None,
        typer.Option(
            "--status", help="Statuses eligible for re-cutting. Default: timing_mismatch."
        ),
    ] = None,
    language: Annotated[list[str] | None, typer.Option("--language")] = None,
    content_type: Annotated[list[str] | None, typer.Option("--content-type")] = None,
    record_id: Annotated[list[str] | None, typer.Option("--record-id")] = None,
    min_similarity: Annotated[
        float,
        typer.Option("--min-similarity", help="Minimum greedy ASR similarity required to re-cut."),
    ] = DEFAULT_REALIGN_MIN_SIMILARITY,
    min_log_prob: Annotated[
        float,
        typer.Option("--min-log-prob", help="Minimum mean CTC log-prob required to re-cut."),
    ] = DEFAULT_REALIGN_MIN_LOG_PROB,
    min_duration: Annotated[
        float,
        typer.Option("--min-duration", help="Minimum aligned span duration (s)."),
    ] = DEFAULT_REALIGN_MIN_DURATION,
    max_duration: Annotated[
        float,
        typer.Option("--max-duration", help="Maximum aligned span duration (s)."),
    ] = DEFAULT_REALIGN_MAX_DURATION,
    start_padding: Annotated[
        float,
        typer.Option("--start-padding", help="Padding (s) kept before aligned_start."),
    ] = DEFAULT_REALIGN_START_PADDING,
    end_padding: Annotated[
        float,
        typer.Option("--end-padding", help="Padding (s) kept after aligned_end."),
    ] = DEFAULT_REALIGN_END_PADDING,
    target_status: Annotated[
        str,
        typer.Option(
            "--target-status",
            help="Metadata status assigned to re-cut clips. Default: needs_review.",
        ),
    ] = "needs_review",
    audio_format: Annotated[str, typer.Option("--audio-format")] = "wav",
    limit: Annotated[int, typer.Option("--limit", help="Maximum clips to re-cut (0 = all).")] = 0,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run", help="Count eligible clips without cutting audio or editing CSV."
        ),
    ] = False,
) -> None:
    """Re-cut high-confidence drifted clips from archived source audio using alignment_report.csv."""
    stats = realign_from_report(
        metadata_path=metadata,
        alignment_report_path=alignment_report,
        output_dir=output_dir,
        realign_report_path=realign_report,
        statuses=set(status) if status else None,
        languages=set(language or []),
        content_types=set(content_type or []),
        record_ids=set(record_id or []),
        min_similarity=min_similarity,
        min_log_prob=min_log_prob,
        min_duration=min_duration,
        max_duration=max_duration,
        start_padding=start_padding,
        end_padding=end_padding,
        target_status=target_status,
        audio_format=audio_format,
        limit=limit,
        dry_run=dry_run,
    )
    typer.echo(" ".join(f"{key}={value}" for key, value in stats.items()))


@preprocess_app.command("enhance")
def preprocess_enhance(
    metadata: Annotated[
        Path,
        typer.Option("--metadata", help="Metadata CSV to selectively enhance."),
    ] = Path("data/processed/metadata_merged.csv"),
    report: Annotated[
        Path,
        typer.Option("--report", help="Output CSV summarizing selective enhancement decisions."),
    ] = Path("data/processed/enhancement_report.csv"),
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Processed tree root for enhanced_chunks/."),
    ] = None,
    enhance_model: Annotated[
        str,
        typer.Option("--enhance-model", help="Hugging Face speech enhancement model ID."),
    ] = DEFAULT_ENHANCE_MODEL,
    align_model: Annotated[
        str,
        typer.Option("--align-model", help="CTC ASR model ID for before/after phoneme gate."),
    ] = DEFAULT_ALIGN_MODEL,
    device: Annotated[
        DeviceOption,
        typer.Option("--device", help="Execution device: auto, cpu, cuda."),
    ] = "auto",
    language: Annotated[list[str] | None, typer.Option("--language")] = None,
    content_type: Annotated[list[str] | None, typer.Option("--content-type")] = None,
    catalog_id: Annotated[list[str] | None, typer.Option("--catalog-id")] = None,
    record_id: Annotated[list[str] | None, typer.Option("--record-id")] = None,
    status: Annotated[
        list[str] | None,
        typer.Option("--status", help="Statuses to consider. Default: candidate, accepted."),
    ] = None,
    max_snr_db: Annotated[
        float,
        typer.Option("--max-snr-db", help="Enhance clips with SNR <= this threshold (dB)."),
    ] = DEFAULT_MAX_SNR_DB,
    min_noise_db: Annotated[
        float,
        typer.Option(
            "--min-noise-db",
            help="Enhance clips with 10th-percentile noise floor >= this threshold (dB).",
        ),
    ] = DEFAULT_MIN_NOISE_DB,
    min_clip_pct: Annotated[
        float,
        typer.Option("--min-clip-pct", help="Enhance clips with clipping >= this percentage."),
    ] = DEFAULT_MIN_CLIP_PCT,
    force_all: Annotated[
        bool,
        typer.Option("--force-all", help="Bypass acoustic screening and test all matched clips."),
    ] = False,
    verify_asr: Annotated[
        bool,
        typer.Option(
            "--verify-asr/--no-verify-asr",
            help="Gate kept enhanced clips using before/after omniASR similarity and log-prob.",
        ),
    ] = True,
    max_sim_drop: Annotated[
        float,
        typer.Option("--max-sim-drop", help="Reject enhancement if ASR similarity drops more."),
    ] = DEFAULT_MAX_SIM_DROP,
    max_logp_drop: Annotated[
        float,
        typer.Option("--max-logp-drop", help="Reject enhancement if CTC log-prob drops more."),
    ] = DEFAULT_MAX_LOGP_DROP,
    apply_metadata: Annotated[
        bool,
        typer.Option(
            "--apply-metadata",
            help="Point metadata chunk_audio to kept enhanced WAVs and clear stale segments.",
        ),
    ] = False,
    refresh: Annotated[
        bool,
        typer.Option("--refresh", help="Re-enhance clips even if an enhanced WAV already exists."),
    ] = False,
    limit: Annotated[int, typer.Option("--limit", help="Maximum candidate clips to enhance.")] = 0,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Screen clips acoustically without loading GPU models."),
    ] = False,
) -> None:
    """Selectively enhance noisy clips with NVIDIA RE-USE, gated by omniASR similarity."""
    stats = enhance_metadata(
        metadata_path=metadata,
        report_path=report,
        output_dir=output_dir,
        enhance_model_id=enhance_model,
        align_model_id=align_model,
        device=device,
        languages=set(language or []),
        content_types=set(content_type or []),
        catalog_ids=set(catalog_id or []),
        record_ids=set(record_id or []),
        statuses=set(status) if status else None,
        max_snr_db=max_snr_db,
        min_noise_db=min_noise_db,
        min_clip_pct=min_clip_pct,
        force_all=force_all,
        verify_asr=verify_asr,
        max_sim_drop=max_sim_drop,
        max_logp_drop=max_logp_drop,
        apply_metadata=apply_metadata,
        refresh=refresh,
        limit=limit,
        dry_run=dry_run,
    )
    typer.echo(" ".join(f"{key}={value}" for key, value in stats.items()))


@app.command()
def discover(
    catalog_id: Annotated[str, typer.Option("--catalog-id")] = "",
    filter_expr: Annotated[str, typer.Option("--filter")] = "",
    output_dir: Annotated[Path, typer.Option("--output-dir")] = Path("data/raw_sources"),
    dry_run: bool = False,
) -> None:
    # First implementation keeps discovery inside archive. This command exposes
    # the catalog scope that archive would inspect.
    del output_dir, dry_run
    for entry in list_entries(catalog_id=catalog_id, filter_expr=filter_expr):
        typer.echo(f"{entry.id}\t{entry.source_url}\t{entry.app_url}")


@app.command()
def status(input_index: Annotated[Path, typer.Option("--input-index")]) -> None:
    for row in summarize_index(input_index):
        typer.echo(
            f"{row['catalog_id']}: pages={row['pages_archived']} "
            f"audio={row['audio_found']} timings={row['timings_found']} "
            f"statuses={row['statuses']}"
        )


@app.command()
def review(
    metadata: Annotated[Path, typer.Argument(help="Processed metadata CSV to review.")],
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8050,
    debug: bool = False,
) -> None:
    run_review_ui(metadata, host=host, port=port, debug=debug)
