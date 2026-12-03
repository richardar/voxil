# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "pyannote.audio",
#     "nemo_toolkit[asr]",
#     "soundfile",
#     "python-dotenv",
# ]
# ///
#
# The block above is read by `uv run`: it installs these packages for this
# script automatically, so there is no separate requirements file to manage.

"""
Baseline benchmark for voxil.

Runs existing diarization models, unmodified, on our test audio and
records how long each one takes and how accurate it is (DER, lower is
better). These are the numbers voxil has to beat.

    uv run benchmarks/baseline.py                          # all models
    uv run benchmarks/baseline.py --model pyannote         # just one
    uv run benchmarks/baseline.py --model sortformer-v2.1

If a model runs out of GPU memory on a file, that file is recorded as
"OOM" in the results instead of stopping the whole benchmark.

Audio lives in benchmarks/data/<dataset>/audio/. If a file has a matching
reference in benchmarks/data/<dataset>/rttm/ (same name, .rttm), we also
score its accuracy.
"""

import argparse
import csv
import os
import time
from pathlib import Path
import logging
import soundfile
import torch
from dotenv import load_dotenv
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

DATA_DIR = Path("benchmarks/data")
RESULTS_FILE = Path("benchmarks/results/baseline.csv")

# init logger
logging.basicConfig(level=logging.INFO)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

logging.info(f"USING: {DEVICE}")


# init logger
logging.basicConfig(level=logging.INFO)


# ---------------------------------------------------------------------------
# Model 1: pyannote
# ---------------------------------------------------------------------------

def load_pyannote():
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1",
        token=os.environ["HF_TOKEN"],
    )
    pipeline.to(DEVICE)
    return pipeline


def diarize_with_pyannote(pipeline, audio_path):
    output = pipeline(str(audio_path))
    return output.speaker_diarization


# ---------------------------------------------------------------------------
# Model 2: NVIDIA Sortformer v1 (offline)
# ---------------------------------------------------------------------------
# Looks at the whole recording at once. Its attention memory grows with the
# square of the audio length, so long files can run out of GPU memory.

def load_sortformer_v1():
    from nemo.collections.asr.models import SortformerEncLabelModel

    model = SortformerEncLabelModel.from_pretrained(
        "nvidia/diar_sortformer_4spk-v1",
        map_location=DEVICE,
    )
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Model 3: NVIDIA Sortformer v2.1 (streaming)
# ---------------------------------------------------------------------------
# Reads the audio in chunks and keeps a small cache of the speakers it has
# heard so far, so memory stays flat however long the file is. This is
# NVIDIA's recommended way to run Sortformer on long recordings.

def load_sortformer_v2_1():
    from nemo.collections.asr.models import SortformerEncLabelModel

    model = SortformerEncLabelModel.from_pretrained(
        "nvidia/diar_streaming_sortformer_4spk-v2.1",
        map_location=DEVICE,
    )
    model.eval()

    # NVIDIA's "very high latency" settings from the model card: the largest
    # chunks, which give the best throughput for offline batch work.
    # Units are encoder frames (1 frame = 80 ms of audio).
    model.sortformer_modules.chunk_len = 340
    model.sortformer_modules.chunk_right_context = 40
    model.sortformer_modules.fifo_len = 40
    model.sortformer_modules.spkcache_update_period = 300
    model.sortformer_modules.spkcache_len = 188
    return model


def diarize_with_sortformer(model, audio_path):
    # Sortformer returns plain text lines like "12.340 15.020 speaker_0".
    # We convert them into the same format pyannote uses (an Annotation),
    # so both models can be scored the same way.
    lines = model.diarize(audio=[str(audio_path)], batch_size=1, verbose=False)[0]

    result = Annotation()
    for line in lines:
        start, end, speaker = line.split()
        result[Segment(float(start), float(end))] = speaker
    return result


# ---------------------------------------------------------------------------
# Finding audio and scoring results
# ---------------------------------------------------------------------------

def find_audio_files():
    audio_files = []
    for path in sorted(DATA_DIR.glob("*/audio/*")):
        if path.suffix.lower() in (".wav", ".flac", ".mp3", ".ogg"):
            audio_files.append(path)
    return audio_files


def reference_for(audio_path):
    """The hand-labelled answer for this audio file, or None if we don't have one.

    benchmarks/data/ami/audio/X.wav  ->  benchmarks/data/ami/rttm/X.rttm
    """
    dataset_dir = audio_path.parent.parent
    rttm_path = dataset_dir / "rttm" / (audio_path.stem + ".rttm")
    if not rttm_path.exists():
        return None

    # Each RTTM line looks like:
    # SPEAKER <file> 1 <start> <duration> <NA> <NA> <speaker> <NA> <NA>
    reference = Annotation()
    for line in rttm_path.read_text().splitlines():
        fields = line.split()
        if not fields or fields[0] != "SPEAKER":
            continue
        start = float(fields[3])
        duration = float(fields[4])
        speaker = fields[7]
        reference[Segment(start, start + duration)] = speaker
    return reference


def diarization_error_rate(reference, prediction):
    # collar=0 and skip_overlap=False is the strictest setting:
    # every second of every speaker counts, including overlapping speech.
    metric = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    return metric(reference, prediction)


# ---------------------------------------------------------------------------
# Running the benchmark
# ---------------------------------------------------------------------------

def benchmark(model_name, load_model, diarize, audio_files):
    print(f"\n=== {model_name} ===")

    start = time.perf_counter()
    model = load_model()
    print(f"Model loaded in {time.perf_counter() - start:.1f}s")

    # The first run on a GPU is slower (CUDA start-up, kernel compilation),
    # so do one run we don't time.
    try:
        diarize(model, audio_files[0])
    except torch.OutOfMemoryError:
        print("Warm-up ran out of GPU memory; still trying each file below.")
        torch.cuda.empty_cache()

    results = []
    for audio_path in audio_files:
        audio_seconds = soundfile.info(str(audio_path)).duration

        start = time.perf_counter()
        try:
            prediction = diarize(model, audio_path)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()  # give the memory back before the next file
            print(f"{audio_path.name}: {audio_seconds:.0f}s of audio, OUT OF GPU MEMORY")
            results.append({
                "model": model_name,
                "dataset": audio_path.parent.parent.name,
                "file": audio_path.name,
                "audio_seconds": round(audio_seconds, 2),
                "status": "OOM",
                "run_seconds": None,
                "speed": None,
                "der": None,
            })
            continue
        run_seconds = time.perf_counter() - start

        speed = audio_seconds / run_seconds  # 60 means one hour of audio per minute

        reference = reference_for(audio_path)
        if reference is None:
            der = None
            der_text = "no reference"
        else:
            der = diarization_error_rate(reference, prediction)
            der_text = f"DER {der:.1%}"

        print(f"{audio_path.name}: {audio_seconds:.0f}s of audio in "
              f"{run_seconds:.1f}s ({speed:.0f}x real time), {der_text}")

        results.append({
            "model": model_name,
            "dataset": audio_path.parent.parent.name,
            "file": audio_path.name,
            "audio_seconds": round(audio_seconds, 2),
            "status": "ok",
            "run_seconds": round(run_seconds, 2),
            "speed": round(speed, 1),
            "der": None if der is None else round(der, 4),
        })

    finished = [r for r in results if r["status"] == "ok"]
    failed = len(results) - len(finished)
    if finished:
        total_audio = sum(r["audio_seconds"] for r in finished)
        total_time = sum(r["run_seconds"] for r in finished)
        print(f"Total: {total_audio / 60:.1f} min of audio in {total_time:.1f}s "
              f"({total_audio / total_time:.0f}x real time)")
    if failed:
        print(f"{failed} file(s) ran out of GPU memory")

    # Free this model's GPU memory so the next model starts with a clean card.
    del model
    torch.cuda.empty_cache()

    return results


def save_results(results):
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults saved to {RESULTS_FILE}")


def main():
    parser = argparse.ArgumentParser(description="Time and score existing diarization models.")
    parser.add_argument(
        "--model",
        choices=["pyannote", "sortformer-v1", "sortformer-v2.1", "all"],
        default="all",
    )
    args = parser.parse_args()

    load_dotenv()  # puts HF_TOKEN from the .env file into os.environ
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN is missing: copy .env.example to .env and add your Hugging Face token.")

    audio_files = find_audio_files()
    if not audio_files:
        raise SystemExit(f"No audio found in {DATA_DIR}/<dataset>/audio/")
    print("Loaded Audio files")
    print(f"Found {len(audio_files)} audio file(s). Running on: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name()}")

    results = []
    if args.model in ("pyannote", "all"):
        results += benchmark("pyannote", load_pyannote, diarize_with_pyannote, audio_files)
    if args.model in ("sortformer-v1", "all"):
        results += benchmark("sortformer-v1", load_sortformer_v1, diarize_with_sortformer, audio_files)
    if args.model in ("sortformer-v2.1", "all"):
        results += benchmark("sortformer-v2.1", load_sortformer_v2_1, diarize_with_sortformer, audio_files)

    save_results(results)


if __name__ == "__main__":
    main()
