"""
Extra benchmarks for the final model: DNSMOS (speech quality) and computational complexity.

DNSMOS (P.835) is a non-intrusive estimate of human speech-quality ratings:
  - SIG: quality of the speech signal itself (distortion of the speech).
  - BAK: intrusiveness of everything that is not speech (higher = less intrusive background).
  - OVRL: overall quality.
It assumes the clip contains speech, so it is only meaningful on samples whose background is speech.
In our task the target (clean mix) is the background, so the background speech is the "signal" and
any residual trigger (or other non-speech background) counts as "noise".

DNSMOS is level-dependent (rescaling a clip alone moves BAK and SIG), so mix, model output and clean mix are
loudness-normalized to the same target (see `loudness_normalize`) before scoring.
"""

import platform
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

# FSD50K background labels that denote (non-babble) human speech.
# FSD50K labels are propagated to their ancestors in the AudioSet ontology, so a speech clip also carries
# `Speech` and `Human_voice`. Babble is deliberately excluded: DNSMOS (and the DNS challenge) treats it as noise.
SPEECH_BG_LABELS: frozenset[str] = frozenset(
    {
        "Speech",
        "Male_speech_and_man_speaking",
        "Female_speech_and_woman_speaking",
        "Conversation",
        "Narration_and_monologue",
        "Human_voice",
    }
)
# Labels that indicate speech is present at all (used only to report how many samples contain any speech).
SPEECH_PRESENCE_LABELS: frozenset[str] = frozenset({"Speech", "Conversation", "Narration_and_monologue"})

DNSMOS_FIELDS = ("p808", "sig", "bak", "ovrl")  # Order returned by torchmetrics
DNSMOS_TARGET_LUFS = -48.0  # Common loudness every source is normalized to before DNSMOS


def is_speech_only_background(bg_categories: Iterable[str]) -> bool:
    """
    True if the sample's backgrounds are all speech.

    `bg_categories` is the union of the FSD50K labels of all backgrounds in the sample (see
    `MisophoniaItem.background_categories`), so every label must be a speech label and at least one must be `Speech`.
    """
    labels = set(bg_categories)
    return "Speech" in labels and labels <= SPEECH_BG_LABELS


def has_speech_background(bg_categories: Iterable[str]) -> bool:
    """True if at least one background contains speech (possibly mixed with other non-speech backgrounds)."""
    return len(set(bg_categories) & SPEECH_PRESENCE_LABELS) > 0


def loudness_normalize(
    audio: torch.Tensor, sample_rate: int, target_lufs: float = DNSMOS_TARGET_LUFS
) -> tuple[torch.Tensor, dict[str, float | bool | None]]:
    """
    Scale a (possibly multichannel) clip to an integrated loudness of `target_lufs` (ITU-R BS.1770, via pyloudnorm).

    Loudness is measured on all channels together and one gain is applied to every channel, so interaural level
    differences are preserved. The audio is not clipped or limited: if the scaled peak exceeds full scale (|x| > 1)
    the clip is only flagged, so callers can count or exclude such samples.

    Args:
        audio: [C, T] or [T] waveform. Padding must already be removed.
        sample_rate: Sample rate of `audio`.
        target_lufs: Target integrated loudness in LUFS.

    Returns:
        The scaled audio (same shape) and a dict with the measured loudness before scaling (None if the clip is
        silent, in which case it is returned unchanged), the applied gain in dB, the peak after scaling and whether
        that peak exceeds full scale.
    """
    import pyloudnorm

    meter = pyloudnorm.Meter(sample_rate)

    def measure(x: torch.Tensor) -> float:
        data = x.numpy().T if x.ndim == 2 else x.numpy()  # pyloudnorm expects [T, C]
        return meter.integrated_loudness(data.astype(np.float64))

    audio = audio.detach().float().cpu()
    loudness = measure(audio)
    loudness_before = float(loudness) if np.isfinite(loudness) else None
    gain_db = 0.0
    # The -70 LUFS absolute gate makes the measurement level-dependent for very quiet clips (blocks gated out before
    # scaling are counted after), so one scaling step can miss the target. Re-measure and correct a few times.
    for _ in range(5):
        if not np.isfinite(loudness) or abs(target_lufs - loudness) < 0.01:
            break
        gain_db += target_lufs - loudness
        loudness = measure(audio * (10 ** (gain_db / 20)))
    audio = audio * (10 ** (gain_db / 20))
    peak = float(audio.abs().max())
    return audio, {
        "loudness_lufs_before": loudness_before,
        "gain_db": float(gain_db),
        "peak_after": peak,
        "clipped": peak > 1.0,
    }


def compute_dnsmos(
    audio: torch.Tensor,
    sample_rate: int,
    *,
    personalized: bool = False,
    num_threads: int | None = None,
) -> dict[str, float]:
    """
    Compute DNSMOS for one (possibly multichannel) clip.

    DNSMOS is defined for mono 16 kHz audio. Each channel is scored separately (torchmetrics resamples to 16 kHz
    internally and loops clips shorter than 9.01 s) and the scores are averaged over channels (ears).
    The audio is scored at the level it is given: normalize it first (see `loudness_normalize`).

    Args:
        audio: [C, T] or [T] waveform. Padding must already be removed.
        sample_rate: Sample rate of `audio`.
        personalized: Whether to use the personalized model that penalizes interfering speakers.
        num_threads: Number of onnxruntime CPU threads.

    Returns:
        Dict with keys p808, sig, bak, ovrl.
    """
    from torchmetrics.functional.audio.dnsmos import deep_noise_suppression_mean_opinion_score

    audio = audio.detach().float().cpu()
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    scores = deep_noise_suppression_mean_opinion_score(
        audio, fs=sample_rate, personalized=personalized, device="cpu", num_threads=num_threads
    )  # [C, 4]
    scores = scores.reshape(-1, len(DNSMOS_FIELDS)).mean(dim=0)
    return {field: float(scores[i]) for i, field in enumerate(DNSMOS_FIELDS)}


def summarize(values: Iterable[float], *, n_bootstrap: int = 10_000, seed: int = 0) -> dict[str, float | int]:
    """Mean, std, median and a 95% percentile-bootstrap CI of the mean."""
    arr = np.asarray(list(values), dtype=float)
    n = len(arr)
    if n == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    boot_means = rng.choice(arr, size=(n_bootstrap, n), replace=True).mean(axis=1) if n > 1 else arr
    return {
        "n": int(n),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(arr)),
        "ci95_mean_low": float(np.percentile(boot_means, 2.5)),
        "ci95_mean_high": float(np.percentile(boot_means, 97.5)),
    }


def aggregate_dnsmos(rows: list[dict], *, sources: tuple[str, ...], reference_sources: tuple[str, ...]) -> dict:
    """
    Aggregate per-sample DNSMOS rows.

    Each row has `scores[source][field]`. Reports, per group (all / triggers / controls), the summary of every
    source and field, and the paired difference of each source against each reference source.
    """
    groups = {
        "all": rows,
        "trigger": [r for r in rows if r["is_trigger"]],
        "control": [r for r in rows if not r["is_trigger"]],
    }
    res = {}
    for group_name, group_rows in groups.items():
        group_res: dict = {"n_samples": len(group_rows)}
        for source in sources:
            group_res[source] = {
                field: summarize(r["scores"][source][field] for r in group_rows) for field in DNSMOS_FIELDS
            }
        for source in sources:
            for ref in reference_sources:
                if ref == source:
                    continue
                group_res[f"delta_{source}_minus_{ref}"] = {
                    field: summarize(r["scores"][source][field] - r["scores"][ref][field] for r in group_rows)
                    for field in DNSMOS_FIELDS
                }
        res[group_name] = group_res
    return res


def cpu_name() -> str:
    """Best-effort CPU model name."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def count_flops(model: torch.nn.Module, args: tuple, kwargs: dict | None = None) -> tuple[int, dict[str, int]]:
    """
    Count FLOPs of one forward pass with `torch.utils.flop_counter.FlopCounterMode`.

    Counts matmul/conv/attention ops (1 MAC = 2 FLOPs); element-wise ops (activations, norms, adds) are not counted,
    which is the usual convention (same as thop/ptflops MAC counts).

    Returns:
        Total FLOPs and FLOPs per top-level submodule.
    """
    model.eval()
    counter = FlopCounterMode(display=False, depth=2)
    with torch.no_grad(), counter:
        model(*args, **(kwargs or {}))
    total = int(counter.get_total_flops())
    per_module = {
        name: int(sum(ops.values()))
        for name, ops in counter.get_flop_counts().items()
        if name.count(".") <= 1 and name != "Global"
    }
    return total, per_module


def time_forward(
    fn: Callable[[], object],
    *,
    warm_up: int,
    repeats: int,
) -> dict[str, float]:
    """Time `fn()` (no args) on CPU. Returns latency statistics in milliseconds."""
    with torch.no_grad():
        for _ in range(warm_up):
            fn()
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            fn()
            times.append((time.perf_counter() - start) * 1000)
    arr = np.asarray(times)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "repeats": int(repeats),
    }
