"""Guarded sample-clock adapter around Faster-Whisper's existing decoder.

Small bounded PTS jitter does not justify repeatedly cutting codec frames.
The caller must opt in; large gaps, rate changes and missing timestamps fail.
This module never pads, trims, stretches or otherwise edits the decoded array.
"""

from dataclasses import replace
from fractions import Fraction
import hashlib
import math
from pathlib import Path

from .events import require_ms


def audit_frames(frames, *, container_origin_ms=0, max_jitter_ms=25):
    """Bound every decoded frame against first PTS + cumulative sample count.

    This is an explicit clock approximation, not proof that short gaps are
    jitter. The fixed tolerance also becomes the causal input-arrival guard.
    """
    require_ms(max_jitter_ms, "max_jitter_ms")
    if max_jitter_ms > 1000:
        raise ValueError("max_jitter_ms must be at most 1000")
    if not math.isfinite(container_origin_ms):
        raise ValueError("container origin must be finite")
    count = total = 0
    first = previous = rate = layout = None
    residual_min = residual_max = Fraction(0)
    for frame in frames:
        if frame.pts is None or frame.time_base is None or frame.time_base <= 0:
            raise ValueError("sample clock needs valid audio PTS")
        if type(frame.sample_rate) is not int or frame.sample_rate <= 0 or frame.samples <= 0:
            raise ValueError("audio rate and frame sample count must be positive")
        current_layout = frame.layout.name
        if rate is None:
            rate, layout = frame.sample_rate, current_layout
        elif (frame.sample_rate, current_layout) != (rate, layout):
            raise ValueError("audio rate or layout changed")
        stamp = Fraction(frame.pts) * frame.time_base
        if previous is not None and stamp <= previous:
            raise ValueError("audio PTS must increase")
        if first is None:
            first = stamp
        residual = (stamp - first - Fraction(total, rate)) * 1000
        if abs(residual) > max_jitter_ms:
            raise ValueError("audio PTS drift/gap exceeds sample-clock tolerance")
        residual_min = min(residual_min, residual)
        residual_max = max(residual_max, residual)
        previous = stamp
        total += frame.samples
        count += 1
    if not count:
        raise ValueError("no decoded audio frames")
    first_ms = float(first * 1000) - container_origin_ms
    if first_ms < 0:
        raise ValueError("audio starts before the supported media origin")
    return {
        "policy": "bounded_pts_jitter_upstream_sample_clock_v1",
        "source_sample_rate": rate, "source_layout": layout,
        "decoded_frame_count": count, "source_samples": total,
        "first_sample_media_ms": first_ms, "audio_offset_ms": round(first_ms),
        "sample_duration_ms": total * 1000 / rate,
        "pts_residual_min_ms": float(residual_min),
        "pts_residual_max_ms": float(residual_max),
        "pts_residual_last_ms": float(residual),
        "max_jitter_ms": max_jitter_ms,
        # One extra ms covers rounding the first sample to integer media time.
        "input_arrival_guard_ms": max_jitter_ms + 1,
        "inserted_gap_samples": 0, "discarded_overlap_samples": 0,
        "limitation": "bounded sample-clock approximation; no exact per-sample media-PTS claim",
    }


def decode_sample_clock(path, *, sample_rate=16000, max_jitter_ms=25):
    """Audit raw PTS strictly, then reuse the unmodified upstream decode_audio."""
    import av
    import numpy as np
    from faster_whisper import audio as upstream

    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError("source has no audio stream")
        starts = [float(s.start_time * s.time_base) * 1000
                  for s in list(container.streams.audio) + list(container.streams.video)
                  if s.start_time is not None and s.time_base is not None]
        origin = container.start_time / 1000 if container.start_time is not None else min(starts, default=0)
        audit = audit_frames(container.decode(audio=0),
                             container_origin_ms=origin,
                             max_jitter_ms=max_jitter_ms)
        audit['container_origin_ms'] = origin
    samples = upstream.decode_audio(str(path), sampling_rate=sample_rate)
    if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all():
        raise ValueError("upstream decoder did not return finite mono samples")
    expected = audit["source_samples"] * sample_rate / audit["source_sample_rate"]
    if abs(len(samples) - expected) > 1:
        raise ValueError("upstream sample count differs from audited decoded frames")
    audit.update(sample_rate=sample_rate, output_samples=len(samples),
                 output_duration_ms=len(samples) * 1000 / sample_rate,
                 upstream_decoder="faster_whisper.audio.decode_audio",
                 upstream_module_sha256=hashlib.sha256(Path(upstream.__file__).read_bytes()).hexdigest(),
                 waveform_sha256=hashlib.sha256(samples.tobytes()).hexdigest())
    return samples, audit


def guard_availability(result, guard_ms):
    """Delay arrival/compute/availability, leaving spoken content times intact."""
    require_ms(guard_ms, "guard_ms")
    if "input_arrival_guard_ms" in result.metadata:
        raise ValueError("input-arrival guard was already applied")
    windows = [dict(w, content_end_ms=w["received_until_ms"],
                    received_until_ms=w["received_until_ms"] + guard_ms,
                    processing_start_ms=w["processing_start_ms"] + guard_ms,
                    available_at_ms=w["available_at_ms"] + guard_ms)
               for w in result.windows]
    return replace(result,
                   events=[replace(e, available_at_ms=e.available_at_ms + guard_ms) for e in result.events],
                   windows=windows,
                   metadata=dict(result.metadata, input_arrival_guard_ms=guard_ms))
