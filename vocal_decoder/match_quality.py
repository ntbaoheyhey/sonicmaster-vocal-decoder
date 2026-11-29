"""Find the lowest blend ratio that reaches the decoder's whole-mix Production Quality.

Use `python -m vocal_decoder.match_quality --help` for WAV input.
The search API accepts a callable that measures PQ on an actual blend at a given ratio.
"""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import soundfile as sf

from .compare import BLEND_RATIOS, blend


@dataclass(frozen=True)
class Bracket:
    low: float
    high: float
    initial: float


def pq_brackets(target, grid_pq):
    """Find distinct crossings in the historical 16-ratio grid, ordered by ratio."""
    if len(grid_pq) != len(BLEND_RATIOS) or not all(math.isfinite(x) for x in (target, *grid_pq)):
        raise ValueError("Supply a finite target and one finite PQ value per blend ratio")
    found = {}
    for i, (left, right) in enumerate(zip(grid_pq, grid_pq[1:])):
        low, high = BLEND_RATIOS[i:i+2]
        if not min(left, right)-1e-12 <= target <= max(left, right)+1e-12:
            continue
        if abs(right-left) <= 1e-12:
            starts = (low, high) if abs(left-target) <= 1e-12 else ()
        else:
            fraction = min(1., max(0., (target-left)/(right-left)))
            starts = (low*(1-fraction) + high*fraction,)
        for ratio in starts:
            found.setdefault(round(ratio, 12), Bracket(low, high, ratio))
    return [found[k] for k in sorted(found)]


def refine_pq(target, bracket, measure_ratio, tolerance=.001, iterations=12):
    """Measure native mixes inside a chosen bracket. Each returned trial contains its physical PQ."""
    lo, hi, initial = bracket.low, bracket.high, bracket.initial
    if not (0 <= lo <= initial <= hi <= 1 and math.isfinite(target) and
            math.isfinite(tolerance) and tolerance > 0 and isinstance(iterations, int) and iterations > 0):
        raise ValueError("Invalid target, bracket, tolerance, or bisection count")
    values = {}

    def score(ratio):
        if ratio not in values:
            pq = float(measure_ratio(ratio))
            if not math.isfinite(pq):
                raise ValueError("Every measured waveform must have a finite PQ")
            values[ratio] = pq
        return values[ratio] - target

    def closest():
        return min(values, key=lambda r: (abs(values[r]-target), abs(r-initial), r))

    def result(reason, ratio=None):
        ratio = closest() if ratio is None else ratio
        gap = values[ratio] - target
        return dict(ratio=ratio, pq=values[ratio], gap=gap, qualified=abs(gap) <= tolerance,
                    reason=reason, trials=[dict(ratio=r, pq=p) for r,p in values.items()])

    def sign_change():
        ratios = sorted(values)
        intervals = [(a,b) for a,b in zip(ratios, ratios[1:]) if (values[a]-target)*(values[b]-target) < 0]
        return min(intervals, key=lambda p: (max(0., p[0]-initial, initial-p[1]), p[1]-p[0], p[0]), default=None)

    for ratio in (initial, lo, hi):
        score(ratio)
    if abs(score(initial)) <= tolerance:
        return result("initial_within_tolerance", initial)
    if abs(score(closest())) <= tolerance:
        return result("grid_endpoint_within_tolerance")
    pair = sign_change()
    if pair is None:
        for i in range(1, 8):
            score(lo+(hi-lo)*i/8)
        if abs(score(closest())) <= tolerance:
            return result("subgrid_within_tolerance")
        pair = sign_change()
    if pair is None:
        return result("no_observed_sign_change")
    left, right = pair
    for _ in range(iterations):
        mid = (left+right)/2
        if mid in (left, right):
            break
        gap = score(mid)
        if abs(gap) <= tolerance:
            return result("bisection_within_tolerance")
        if score(left)*gap < 0:
            right = mid
        else:
            left = mid
    return result("bisection_limit")


def match_file(target, measure_ratio):
    """Score all physical grid nodes, select the lowest registered crossing, then verify its PQ."""
    if not math.isfinite(target):
        raise ValueError("The decoder PQ must be finite")
    measured = {}
    def cached(ratio):
        if ratio not in measured:
            measured[ratio] = float(measure_ratio(ratio))
        return measured[ratio]
    grid = [cached(r) for r in BLEND_RATIOS]
    brackets = pq_brackets(target, grid)
    selected = refine_pq(target, brackets[0], cached) if brackets else None
    position = "within" if brackets else ("above" if target > max(grid) else "below")
    return dict(target_pq=target, grid_position=position, tolerance=.001, max_bisections=12,
                grid=[dict(ratio=r, pq=p) for r,p in zip(BLEND_RATIOS,grid)],
                crossings=[asdict(b) for b in brackets], selected=selected, physical_blends_scored=len(measured))


def read_clip(path, frames):
    with sf.SoundFile(path) as stream:
        if stream.samplerate != 44100 or stream.channels != 2 or not 0 < frames <= len(stream):
            raise ValueError(f"Expected at least {frames} aligned stereo frames at 44.1 kHz in {path}")
        wave = stream.read(frames, dtype="float32", always_2d=True)
    if not np.isfinite(wave).all():
        raise ValueError(f"Nonfinite audio in {path}")
    return wave


def cpu_predictor(checkpoint):
    import torch
    from audiobox_aesthetics.infer import AesPredictor, AXES_NAME
    from audiobox_aesthetics.model.aes import AesMultiOutput, Normalize
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    keys = ("proj_num_layer","proj_ln","proj_act_fn","proj_dropout","nth_layer",
            "use_weighted_layer_sum","precision","normalize_embed","output_dim")
    model = AesMultiOutput(**{k: state["model_cfg"][k] for k in keys}, target_transform=state["target_transform"])
    model.load_state_dict({k.removeprefix("model."): v for k,v in state["state_dict"].items()}, strict=True)
    model.eval().requires_grad_(False)
    if model.precision != torch.float32 or model.enable_autocast:
        raise ValueError("The physical comparison expects FP32 Audiobox inference")
    # AesPredictor's default initializer automatically selects an accelerator.
    # These fields reproduce its preprocessing and inverse score transforms on CPU.
    predictor = object.__new__(AesPredictor)
    predictor.model, predictor.device = model, torch.device("cpu")
    predictor.data_col, predictor.sample_rate = "path", 16000
    predictor.target_transform = {axis: Normalize(**{k:model.target_transform[axis][k] for k in ("mean","std")})
                                  for axis in AXES_NAME}
    return predictor


def pcm_sha256(wave):
    return hashlib.sha256(np.ascontiguousarray(wave,dtype="<f4").tobytes()).hexdigest()


def file_sha256(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def main():
    import torch
    parser = argparse.ArgumentParser(description="Measure an actual waveform blend at the decoder's whole-mix PQ.")
    parser.add_argument("--degraded", required=True, type=Path, help="Aligned degraded stereo WAV or FLAC")
    parser.add_argument("--original", required=True, type=Path, help="Original SonicMaster output for the same input")
    parser.add_argument("--decoder", required=True, type=Path, help="Conditioned decoder output")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Audiobox Aesthetics predictor checkpoint")
    parser.add_argument("--output-dir", required=True, type=Path, help="Destination for match.json and any qualified float WAV")
    parser.add_argument("--frames", type=int, default=1320960, help="Aligned prefix in stereo frames (default 1320960)")
    args = parser.parse_args()
    x, s, h = [read_clip(path, args.frames) for path in (args.degraded,args.original,args.decoder)]
    torch.set_num_threads(2)
    predictor = cpu_predictor(args.checkpoint)
    out = args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        scratch = Path(tmp)/"scored.wav"
        def pq(wave):
            # Audiobox's file reader averages channels before resampling.
            channels_first = torch.from_numpy(np.ascontiguousarray(wave.T))
            mono = channels_first.mean(dim=0, keepdim=True)
            return float(predictor.forward([{"path":mono, "sample_rate":44100}])[0]["PQ"])
        report = match_file(pq(h), lambda r: pq(blend(x,s,r)))
        report.update(frames=args.frames,sample_rate=44100,channels=2,qualified_wav=None,
                      quality_checkpoint_sha256=file_sha256(args.checkpoint),audiobox_version=version("audiobox-aesthetics"),
                      torch_version=str(torch.__version__),
                      source_pcm_sha256=dict(degraded=pcm_sha256(x),original=pcm_sha256(s),decoder=pcm_sha256(h)))
        selected = report["selected"]
        if selected and selected["qualified"]:
            wave = blend(x,s,selected["ratio"])
            checksum = pcm_sha256(wave)
            path = out/("blend-"+checksum+".wav")
            sf.write(scratch,wave,44100,format="WAV",subtype="FLOAT")
            if pcm_sha256(read_clip(scratch,args.frames)) != checksum:
                raise RuntimeError("Encoded WAV differs from the scored float audio")
            os.replace(scratch,path)
            report.update(qualified_wav=path.name,qualified_pcm_sha256=checksum)
        with NamedTemporaryFile("w",dir=out,delete=False,encoding="utf-8") as fp:
            json.dump(report,fp,indent=2,allow_nan=False)
            fp.write("\n")
        os.replace(fp.name,out/"match.json")
    print(out/"match.json")


if __name__ == "__main__":
    main()
