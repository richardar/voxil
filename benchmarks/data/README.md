# Baseline benchmark data

This folder holds the fixed audio that every voxil change is measured against.
**Do not modify, re-encode or replace these files.** If the baseline ever has to
change, add a new file next to it and record why; never edit this one in place.

## Contents

| File | What it is |
| --- | --- |
| `ami/audio/ES2004a.Mix-Headset.wav` | AMI meeting ES2004a, headset mix: 17 min 29 s, 16 kHz, 16-bit, mono WAV |
| `ami/rttm/ES2004a.Mix-Headset.rttm` | Reference diarization: 4 speakers, 260 segments, 923.4 s of speech |

Why this recording: a real meeting with four speakers, overlapping speech and
long turns. It is part of the AMI **test** set used in published diarization
results, so numbers here can be compared with papers.

The reference covers the whole recording (0 to 1049.35 s), so no separate
evaluation-region (UEM) file is needed.

## Checksums (SHA-256)

```
3e2560b19bee6952c7c7ce041b0f1ea8a7ea9468044c4eea79d2a2c67e24ab0f  ami/audio/ES2004a.Mix-Headset.wav
9869c6146c2fd9595403edb36c2caeda65c12ffa2c0af4ce48d6814b673fd5a9  ami/rttm/ES2004a.Mix-Headset.rttm
```

Check them from this folder with:

```bash
sha256sum -c <<'EOF'
3e2560b19bee6952c7c7ce041b0f1ea8a7ea9468044c4eea79d2a2c67e24ab0f  ami/audio/ES2004a.Mix-Headset.wav
9869c6146c2fd9595403edb36c2caeda65c12ffa2c0af4ce48d6814b673fd5a9  ami/rttm/ES2004a.Mix-Headset.rttm
EOF
```

## Sources and licences

- **Audio:** the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/),
  downloaded from the official mirror, licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  J. Carletta et al., "The AMI meeting corpus: A pre-announcement", MLMI 2006.
- **Reference RTTM:** `only_words/rttms/test/ES2004a.rttm` from
  [BUTSpeechFIT/AMI-diarization-setup](https://github.com/BUTSpeechFIT/AMI-diarization-setup),
  derived from the AMI manual annotations (version 1.6.2). Renamed here to match
  the audio file. Cite: F. Landini, J. Profant, M. Diez, L. Burget, "Bayesian HMM
  clustering of x-vector sequences (VBx) in speaker diarization: theory,
  implementation and analysis on standard tasks", Computer Speech & Language, 2022.
