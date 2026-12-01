# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "pyannote.audio",
#     "nemo_toolkit[asr]",
#     "soundfile",
#     "python-dotenv",
# ]
# ///
"""Baseline: time stock diarization systems on every dataset.

Runs each system, unmodified, over every audio file and records how long it
takes from start to end, plus DER when a reference RTTM exists. These are the
numbers voxil has to beat.

Expected layout (one folder per dataset):

    benchmarks/data/             the committed baseline (see its README.md)
        ami/
            audio/ES2004a.Mix-Headset.wav
            rttm/ES2004a.Mix-Headset.rttm   (optional, same name as the audio)

Point --data at another folder with the same layout to run larger datasets.

Usage (uv installs the dependencies listed above on first run):

    cp .env.example .env         # then put your Hugging Face token in .env
    uv run benchmarks/baseline.py                       # baseline data, both systems
    uv run benchmarks/baseline.py --data datasets --systems pyannote
"""

import argparse
import csv
import os
import time
from pathlib import Path

import soundfile as sf
import torch
from dotenv import load_dotenv
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

load_dotenv()  # reads HF_TOKEN from the nearest .env file

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- Systems we want to beat ------------------------------------------------


def load_pyannote():
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1", token=os.environ.get("HF_TOKEN")
    )
    pipeline.to(DEVICE)

    def run(path):
        return pipeline(str(path)).speaker_diarization

    return run


def load_sortformer(model_name="nvidia/diar_sortformer_4spk-v1"):
    from nemo.collections.asr.models import SortformerEncLabelModel

    model = SortformerEncLabelModel.from_pretrained(model_name, map_location=DEVICE)
    model.eval()

    def run(path):
        # NeMo returns lines like "12.340 15.020 speaker_0"
        lines = model.diarize(audio=[str(path)], batch_size=1, verbose=False)[0]
        annotation = Annotation()
        for line in lines:
            start, end, speaker = line.split()
            annotation[Segment(float(start), float(end))] = speaker
        return annotation

    return run


SYSTEMS = {
    "pyannote": load_pyannote,
    "sortformer": load_sortformer,
}


# --- Helpers ----------------------------------------------------------------


def read_rttm(path):
    """Read a reference RTTM file into a pyannote Annotation."""
    annotation = Annotation()
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if not fields or fields[0] != "SPEAKER":
            continue
        start, duration, speaker = float(fields[3]), float(fields[4]), fields[7]
        annotation[Segment(start, start + duration)] = speaker
    return annotation


def find_files(data_dir):
    """Yield (dataset name, audio path, rttm path or None) for every audio file."""
    for dataset in sorted(p for p in Path(data_dir).iterdir() if p.is_dir()):
        for audio in sorted((dataset / "audio").rglob("*")):
            if audio.suffix.lower() not in AUDIO_EXTENSIONS:
                continue
            rttm = dataset / "rttm" / (audio.stem + ".rttm")
            yield dataset.name, audio, rttm if rttm.exists() else None


# --- Main -------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default="benchmarks/data", help="folder with one subfolder per dataset")
    parser.add_argument("--systems", default="pyannote,sortformer", help=f"comma-separated: {', '.join(SYSTEMS)}")
    parser.add_argument("--out", default="benchmarks/results/baseline.csv", help="where to write per-file results")
    args = parser.parse_args()

    files = list(find_files(args.data))
    if not files:
        raise SystemExit(f"No audio found under {args.data}/<dataset>/audio/")
    print(f"{len(files)} files, device: {DEVICE}"
          + (f" ({torch.cuda.get_device_name()})" if DEVICE.type == "cuda" else ""))

    rows = []
    for system in args.systems.split(","):
        print(f"\n=== {system} ===")
        start = time.perf_counter()
        run = SYSTEMS[system]()
        load_seconds = time.perf_counter() - start
        print(f"model load: {load_seconds:.1f}s")

        run(files[0][1])  # warm-up, not timed (CUDA setup, kernel compilation)

        for dataset, audio, rttm in files:
            duration = sf.info(str(audio)).duration

            start = time.perf_counter()
            hypothesis = run(audio)
            seconds = time.perf_counter() - start

            der = None
            if rttm is not None:
                metric = DiarizationErrorRate(collar=0.0, skip_overlap=False)
                der = metric(read_rttm(rttm), hypothesis)

            rows.append({
                "system": system, "dataset": dataset, "file": audio.name,
                "audio_s": round(duration, 2), "time_s": round(seconds, 2),
                "speed_x": round(duration / seconds, 1),
                "der": None if der is None else round(der, 4),
            })
            print(f"{dataset:>14} {audio.name:<30} {duration:8.1f}s audio "
                  f"{seconds:7.1f}s  {duration / seconds:6.1f}x"
                  + ("" if der is None else f"  DER {der:.1%}"))

    # Per-file results
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Summary per system and dataset
    print("\n=== Summary ===")
    print(f"{'system':<12} {'dataset':<14} {'files':>5} {'audio h':>8} {'time h':>7} {'speed':>7} {'mean DER':>9}")
    groups = {}
    for row in rows:
        groups.setdefault((row["system"], row["dataset"]), []).append(row)
    for (system, dataset), group in groups.items():
        audio = sum(r["audio_s"] for r in group)
        taken = sum(r["time_s"] for r in group)
        ders = [r["der"] for r in group if r["der"] is not None]
        mean_der = f"{sum(ders) / len(ders):.1%}" if ders else "-"
        print(f"{system:<12} {dataset:<14} {len(group):>5} {audio / 3600:>8.2f} "
              f"{taken / 3600:>7.2f} {audio / taken:>6.1f}x {mean_der:>9}")
    print(f"\nPer-file results written to {args.out}")


if __name__ == "__main__":
    main()
