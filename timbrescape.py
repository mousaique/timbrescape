#!/usr/bin/env python3
"""
TimbreScape — Timbral Similarity Explorer
==========================================
Analyse a collection of audio files for timbral similarity, reduce to 2D/3D,
cluster, find nearest neighbours, and play audio — all in an interactive UI.

FEATURE BACKENDS (used in priority order)
------------------------------------------
1. FluCoMa CLI  — complete descriptor set (544 dims):
                    fluid-mfcc          13 coefs × 7 stats =  91
                    fluid-chroma        12 bins  × 7 stats =  84
                    fluid-spectralshape  7 descs × 7 stats =  49
                    fluid-melbands      40 bands × 7 stats = 280
                    fluid-loudness       2 vals  × 7 stats =  14
                    fluid-pitch          2 vals  × 7 stats =  14
                    fluid-onsetsfeature  1 val   × 7 stats =   7
                    + librosa ZCR / RMS / tempo            =   5
                  Install: https://www.flucoma.org/download/
                  then add the bin folder to your PATH.

2. Essentia     — MTG Barcelona MIR library (spectral, rhythm, tonal)
                  pip install essentia

3. librosa      — always available; used for ZCR/RMS/tempo when FluCoMa
                  is active, and as full fallback when it is not
                  pip install librosa

4. openl3       — optional deep-learning embeddings (+512 dims, slow)
                  pip install openl3

INSTALL PYTHON DEPS
-------------------
    pip install librosa soundfile sounddevice numpy scipy scikit-learn \
                umap-learn plotly dash dash-bootstrap-components tqdm

USAGE
-----
    python timbrescape.py /path/to/sounds /another/folder
    python timbrescape.py              # open UI, add folders there
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# ── librosa (required) ───────────────────────────────────────────────────────
try:
    import librosa
    import soundfile as sf
except ImportError:
    print("ERROR: librosa / soundfile missing.\n  pip install librosa soundfile")
    sys.exit(1)

# ── scikit-learn (required) ──────────────────────────────────────────────────
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

# ── UMAP (required) ───────────────────────────────────────────────────────────
try:
    import umap as _umap_mod
    UMAP = _umap_mod.UMAP
except ImportError:
    print("ERROR: umap-learn missing.\n  pip install umap-learn")
    sys.exit(1)

# ── Dash / Plotly (required) ──────────────────────────────────────────────────
try:
    import dash
    import dash_bootstrap_components as dbc
    import plotly.express as px
    import plotly.graph_objects as go
    from dash import Input, Output, State, ctx, dcc, html, no_update
    from dash.dependencies import ALL
except ImportError:
    print("ERROR: dash / plotly missing.\n"
          "  pip install dash dash-bootstrap-components plotly")
    sys.exit(1)

# ── sounddevice (optional playback) ──────────────────────────────────────────
try:
    import sounddevice as sd
    _PLAYBACK = True
except ImportError:
    _PLAYBACK = False

# ── Essentia (optional) ───────────────────────────────────────────────────────
try:
    import essentia.standard as es
    _ESSENTIA = True
except ImportError:
    _ESSENTIA = False

# ── openl3 deep embeddings (optional) ────────────────────────────────────────
try:
    import openl3
    _OPENL3 = True
except ImportError:
    _OPENL3 = False


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

AUDIO_EXT = {
    ".wav", ".aif", ".aiff", ".mp3", ".flac", ".ogg",
    ".m4a", ".opus", ".caf", ".w64", ".bwf", ".rf64",
}
CACHE_VERSION = "ts_v8"
CACHE_PATH    = os.path.expanduser("~/.timbrescape_cache.pkl")

# FluCoMa binaries we need — each descriptor tool + the stats aggregator
_FLUCOMA_BINS = [
    "fluid-mfcc",           # Mel-frequency cepstral coefficients
    "fluid-chroma",         # Pitch-class chroma (chromagram)
    "fluid-spectralshape",  # 7 spectral moments (centroid, spread, skew, kurt, rolloff, flatness, crest)
    "fluid-melbands",       # Mel-frequency spectrum (basis of MFCCs)
    "fluid-loudness",       # EBU R128 momentary loudness + true-peak
    "fluid-pitch",          # Fundamental frequency + confidence
    "fluid-onsetsfeature",  # Frame-wise spectral difference (onset energy)
    "fluid-stats",          # Aggregates time-series → 7 statistics per dimension
]
_FLUCOMA = all(shutil.which(b) for b in _FLUCOMA_BINS)


# ─────────────────────────────────────────────────────────────────────────────
# FLUCOMA EXTRACTOR
# ─────────────────────────────────────────────────────────────────────────────

def _flucoma_run(*args: str) -> bool:
    """Run a FluCoMa CLI command; return True on success."""
    try:
        r = subprocess.run(list(args), capture_output=True, timeout=120)
        return r.returncode == 0
    except Exception:
        return False


def _flucoma_read_csv(path: str) -> Optional[np.ndarray]:
    """Read a FluCoMa-generated CSV (no header, numeric only)."""
    try:
        rows: List[List[float]] = []
        with open(path, newline="") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # Skip any accidental header rows
                try:
                    rows.append([float(x) for x in line.split(",")])
                except ValueError:
                    continue
        if not rows:
            return None
        return np.array(rows, dtype=np.float32)
    except Exception:
        return None


class FluCoMaExtractor:
    """
    Uses the full set of FluCoMa CLI analysis descriptors.

    Each descriptor produces a time-series buffer (frames × dims).
    fluid-stats then collapses every dimension to 7 statistics:
        mean · std · skewness · kurtosis · low-pctile · median · high-pctile

    Each FluCoMa tool uses its own named output argument (not a generic
    "-features"):  -features / -chroma / -loudness / -pitch as appropriate.

    Feature vector (default settings):
    ┌──────────────────────┬──────┬────────┬──────────┐
    │ Descriptor           │ dims │ × stats│ subtotal │
    ├──────────────────────┼──────┼────────┼──────────┤
    │ fluid-mfcc           │  13  │    7   │    91    │
    │ fluid-chroma         │  12  │    7   │    84    │
    │ fluid-spectralshape  │   7  │    7   │    49    │
    │ fluid-melbands       │  40  │    7   │   280    │
    │ fluid-loudness       │   2  │    7   │    14    │
    │ fluid-pitch          │   2  │    7   │    14    │
    │ fluid-onsetsfeature  │   1  │    7   │     7    │
    ├──────────────────────┼──────┼────────┼──────────┤
    │ FluCoMa subtotal     │      │        │   539    │
    ├──────────────────────┼──────┼────────┼──────────┤
    │ librosa ZCR          │   2  │  mean+std        │
    │ librosa RMS          │   2  │  mean+std        │
    │ librosa tempo        │   1  │                  │
    ├──────────────────────┴──────┴────────┼──────────┤
    │ Grand total                          │   544    │
    └──────────────────────────────────────┴──────────┘

    Note: librosa is only used for ZCR, RMS, and tempo — things FluCoMa
    CLI does not expose as standalone descriptors. Chroma uses fluid-chroma,
    not librosa.feature.chroma_stft.
    """

    N_MFCC     = 13
    N_CHROMA   = 12
    N_SS       = 7    # spectral shape always outputs 7 descriptors
    N_MELBANDS = 40
    N_LOUDNESS = 2    # momentary loudness + true-peak
    N_PITCH    = 2    # fundamental frequency + confidence
    N_ONSET    = 1    # single spectral difference value per frame
    N_STATS    = 7    # fluid-stats: mean, std, skew, kurt, lo, mid, hi

    # Per-tool output argument name — each FluCoMa object has its own
    _OUT_ARG: Dict[str, str] = {
        "mfcc":          "-features",
        "chroma":        "-chroma",
        "spectralshape": "-features",
        "melbands":      "-features",
        "loudness":      "-loudness",
        "pitch":         "-pitch",
        "onsetsfeature": "-features",
    }

    @classmethod
    def is_available(cls) -> bool:
        return _FLUCOMA

    @classmethod
    def feature_names(cls) -> List[str]:
        names: List[str] = []
        S = ["mu", "sd", "skew", "kurt", "lo", "mid", "hi"]

        for c in range(cls.N_MFCC):
            for s in S:
                names.append(f"fc_mfcc{c:02d}_{s}")

        for c in range(cls.N_CHROMA):
            for s in S:
                names.append(f"fc_chroma{c:02d}_{s}")

        for d in ["cent", "sprd", "skew", "kurt", "roll", "flat", "crest"]:
            for s in S:
                names.append(f"fc_ss_{d}_{s}")

        for b in range(cls.N_MELBANDS):
            for s in S:
                names.append(f"fc_mel{b:02d}_{s}")

        for d in ["loud", "peak"]:
            for s in S:
                names.append(f"fc_lufs_{d}_{s}")

        for d in ["freq", "conf"]:
            for s in S:
                names.append(f"fc_pitch_{d}_{s}")

        for s in S:
            names.append(f"fc_onset_{s}")

        # librosa extras (ZCR, RMS, tempo — no FluCoMa CLI equivalent)
        names += ["zcr_mu", "zcr_sd", "rms_mu", "rms_sd", "tempo"]
        return names

    # Expected output dimensions per descriptor (n_dims × N_STATS)
    _EXPECTED_DIMS: Dict[str, int] = {
        "mfcc":          13 * 7,   # 91
        "chroma":        12 * 7,   # 84
        "spectralshape":  7 * 7,   # 49
        "melbands":      40 * 7,   # 280
        "loudness":       2 * 7,   # 14
        "pitch":          2 * 7,   # 14
        "onsetsfeature":  1 * 7,   # 7
    }

    @classmethod
    def extract(cls, path: str) -> Optional[np.ndarray]:
        with tempfile.TemporaryDirectory() as tmp:
            feats: List[float] = []

            def _desc_stats(tool: str, extra_args: List[str] = [],
                             n_dims: int = 0) -> bool:
                """
                Run  fluid-<tool>  →  frames CSV
                then fluid-stats   →  stats  CSV
                Append flattened stats to feats; pad with zeros on failure
                so the feature vector length stays consistent.
                """
                out_arg = cls._OUT_ARG.get(tool, "-features")
                frames  = os.path.join(tmp, f"{tool}_frames.csv")
                stats_f = os.path.join(tmp, f"{tool}_stats.csv")

                ok = _flucoma_run(
                    f"fluid-{tool}",
                    "-source", path,
                    out_arg,  frames,
                    *extra_args,
                )
                if ok:
                    ok = _flucoma_run(
                        "fluid-stats",
                        "-source", frames,
                        "-stats",  stats_f,
                        "-numderivs", "0",
                    )
                if ok:
                    arr = _flucoma_read_csv(stats_f)
                    if arr is not None:
                        feats.extend(arr.flatten().tolist())
                        return True

                # Failure path — pad with zeros to keep vector length fixed
                feats.extend([0.0] * n_dims)
                return False

            # ── Run every FluCoMa descriptor ────────────────────────────────
            results = {
                t: _desc_stats(t, args, cls._EXPECTED_DIMS[t])
                for t, args in [
                    ("mfcc",          ["-numcoeffs", str(cls.N_MFCC)]),
                    ("chroma",        ["-numchroma",  str(cls.N_CHROMA)]),
                    ("spectralshape", []),
                    ("melbands",      ["-numbands",   str(cls.N_MELBANDS)]),
                    ("loudness",      []),
                    ("pitch",         []),
                    ("onsetsfeature", []),
                ]
            }

            if not any(results.values()):
                return None   # total failure — skip this file

            failed = [k for k, v in results.items() if not v]
            if failed:
                print(f"  [flucoma] zeros used for: {', '.join(failed)}"
                      f"  ({Path(path).name})")

            # ── librosa: ZCR, RMS, tempo (no FluCoMa CLI equivalent) ────────
            try:
                y, sr = librosa.load(path, sr=22050, mono=True, duration=90.0)
                zcr   = librosa.feature.zero_crossing_rate(y)
                rms   = librosa.feature.rms(y=y)
                oenv  = librosa.onset.onset_strength(y=y, sr=sr)
                tempo = float(librosa.beat.beat_track(
                                onset_envelope=oenv, sr=sr)[0])
                feats += [float(zcr.mean()), float(zcr.std()),
                          float(rms.mean()), float(rms.std()),
                          tempo]
            except Exception:
                feats.extend([0.0] * 5)

            arr = np.array(feats, dtype=np.float32)
            return np.nan_to_num(arr, nan=0., posinf=0., neginf=0.)


# ─────────────────────────────────────────────────────────────────────────────
# LIBROSA EXTRACTOR  (full fallback + always-available chroma/rhythm source)
# ─────────────────────────────────────────────────────────────────────────────

class LibrosaExtractor:
    """
    Pure-Python timbral feature extraction with librosa.

    Feature vector (~81 dims):
        MFCCs              20 × (mean, std)  = 40
        Spectral shape      4 × (mean, std)  =  8
        Spectral contrast   7 × (mean, std)  = 14
        Chroma             12 × mean         = 12
        ZCR + RMS                            =  4
        Rhythm                               =  3
                                    total     81
    """

    SR     = 22050
    HOP    = 512
    N_MFCC = 20

    @classmethod
    def feature_names(cls) -> List[str]:
        names: List[str] = []
        for i in range(cls.N_MFCC):
            names += [f"mfcc{i:02d}_mu", f"mfcc{i:02d}_sd"]
        for t in ["centroid", "bandwidth", "rolloff", "flatness"]:
            names += [f"spec_{t}_mu", f"spec_{t}_sd"]
        for i in range(7):
            names += [f"contrast{i}_mu", f"contrast{i}_sd"]
        for i in range(12):
            names.append(f"chroma{i:02d}_mu")
        names += ["zcr_mu", "zcr_sd", "rms_mu", "rms_sd"]
        names += ["tempo", "onset_mu", "onset_sd"]
        return names

    @classmethod
    def extract(cls, path: str) -> Optional[np.ndarray]:
        try:
            y, sr = librosa.load(path, sr=cls.SR, mono=True, duration=90.0)
            if len(y) < cls.HOP * 4:
                return None
            hop = cls.HOP
            feats: List[float] = []

            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=cls.N_MFCC,
                                         hop_length=hop)
            for row in mfcc:
                feats += [float(row.mean()), float(row.std())]

            for fn in [librosa.feature.spectral_centroid,
                        librosa.feature.spectral_bandwidth,
                        librosa.feature.spectral_rolloff]:
                v = fn(y=y, sr=sr, hop_length=hop)
                feats += [float(v.mean()), float(v.std())]
            v = librosa.feature.spectral_flatness(y=y, hop_length=hop)
            feats += [float(v.mean()), float(v.std())]

            contrast = librosa.feature.spectral_contrast(y=y, sr=sr,
                                                           hop_length=hop)
            for row in contrast:
                feats += [float(row.mean()), float(row.std())]

            chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=hop)
            for row in chroma:
                feats.append(float(row.mean()))

            zcr = librosa.feature.zero_crossing_rate(y, hop_length=hop)
            rms = librosa.feature.rms(y=y, hop_length=hop)
            feats += [float(zcr.mean()), float(zcr.std()),
                      float(rms.mean()), float(rms.std())]

            onset_env = librosa.onset.onset_strength(y=y, sr=sr,
                                                      hop_length=hop)
            tempo = float(librosa.beat.beat_track(
                onset_envelope=onset_env, sr=sr)[0])
            feats += [tempo, float(onset_env.mean()), float(onset_env.std())]

            arr = np.array(feats, dtype=np.float32)
            return np.nan_to_num(arr, nan=0., posinf=0., neginf=0.)

        except Exception as exc:
            print(f"  [skip] {Path(path).name}: {exc}")
            return None


# ─────────────────────────────────────────────────────────────────────────────
# ESSENTIA EXTRAS  (appended when available)
# ─────────────────────────────────────────────────────────────────────────────

class EssentiaExtractor:
    """Additional MIR descriptors from Essentia (appended to the main vector)."""

    N_EXTRA = 12

    @classmethod
    def feature_names(cls) -> List[str]:
        return [
            "ess_lufs", "ess_energy",
            "ess_hfc", "ess_spec_spread", "ess_spec_skew", "ess_spec_kurt",
            "ess_hpcp_mu", "ess_danceability", "ess_dyn_complexity",
            "ess_mel_lo", "ess_mel_mid", "ess_mel_hi",
        ]

    @classmethod
    def extract(cls, path: str) -> List[float]:
        if not _ESSENTIA:
            return []
        try:
            loader  = es.MonoLoader(filename=path, sampleRate=44100)
            audio   = loader()
            w       = es.Windowing(type="hann")
            fft_op  = es.Spectrum()
            frame   = audio[:4096] if len(audio) >= 4096 else np.pad(audio, (0, 4096 - len(audio)))
            spec    = fft_op(w(frame))

            lufs    = float(es.LoudnessEBUR128()(audio)[2])
            energy  = float(np.sum(spec ** 2))
            hfc     = float(es.HFC()(spec))
            cmv     = es.CentralMoments()(spec)
            spread  = float(cmv[2]) if len(cmv) > 2 else 0.
            skew    = float(cmv[3]) if len(cmv) > 3 else 0.
            kurt    = float(cmv[4]) if len(cmv) > 4 else 0.

            peaks   = es.SpectralPeaks()(spec)
            hpcp    = es.HPCP()(peaks[0], peaks[1])
            hpcp_mu = float(np.mean(hpcp))

            dance, _, _ = es.Danceability()(audio)
            dyn, _      = es.DynamicComplexity()(audio)

            melbands = es.MelBands()(spec)
            n        = len(melbands)
            mel_lo   = float(melbands[:n // 3].mean())
            mel_mid  = float(melbands[n // 3: 2 * n // 3].mean())
            mel_hi   = float(melbands[2 * n // 3:].mean())

            return [lufs, energy, hfc, spread, skew, kurt,
                    hpcp_mu, float(dance), float(dyn),
                    mel_lo, mel_mid, mel_hi]
        except Exception:
            return [0.0] * cls.N_EXTRA


# ─────────────────────────────────────────────────────────────────────────────
# OPENL3 DEEP EMBEDDINGS  (optional +512 dims)
# ─────────────────────────────────────────────────────────────────────────────

class OpenL3Extractor:
    N_DIMS = 512

    @classmethod
    def feature_names(cls) -> List[str]:
        return [f"l3_{i:03d}" for i in range(cls.N_DIMS)]

    @classmethod
    def extract(cls, path: str) -> List[float]:
        if not _OPENL3:
            return []
        try:
            audio, sr = sf.read(path)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            emb, _ = openl3.get_audio_embedding(
                audio.astype(np.float32), sr,
                content_type="env",
                embedding_size=cls.N_DIMS,
                center=True, hop_size=1.0,
                verbose=0,
            )
            return list(emb.mean(axis=0).astype(float))
        except Exception:
            return [0.0] * cls.N_DIMS


# ─────────────────────────────────────────────────────────────────────────────
# TOP-LEVEL EXTRACTOR  (selects backend, combines all extras)
# ─────────────────────────────────────────────────────────────────────────────

class AudioFeatureExtractor:
    """
    Orchestrates feature extraction using the best available backends.
    Priority: FluCoMa CLI → librosa  +  optional Essentia  +  optional openl3
    """

    @staticmethod
    def backend_name() -> str:
        return "FluCoMa + librosa" if _FLUCOMA else "librosa"

    @classmethod
    def feature_names(cls, use_essentia: bool = False,
                       use_openl3: bool = False) -> List[str]:
        base = (FluCoMaExtractor.feature_names()
                if _FLUCOMA
                else LibrosaExtractor.feature_names())
        if use_essentia and _ESSENTIA:
            base += EssentiaExtractor.feature_names()
        if use_openl3 and _OPENL3:
            base += OpenL3Extractor.feature_names()
        return base

    @classmethod
    def extract(cls, path: str,
                use_essentia: bool = False,
                use_openl3:   bool = False) -> Optional[np.ndarray]:
        # Primary backend
        if _FLUCOMA:
            feats = FluCoMaExtractor.extract(path)
        else:
            feats = LibrosaExtractor.extract(path)

        if feats is None:
            return None

        extras: List[float] = []
        if use_essentia and _ESSENTIA:
            extras += EssentiaExtractor.extract(path)
        if use_openl3 and _OPENL3:
            extras += OpenL3Extractor.extract(path)

        if extras:
            feats = np.concatenate([feats, np.array(extras, dtype=np.float32)])

        return np.nan_to_num(feats, nan=0., posinf=0., neginf=0.)

    @staticmethod
    def file_key(path: str) -> str:
        try:
            st  = os.stat(path)
            raw = f"{path}|{st.st_size}|{st.st_mtime}|{CACHE_VERSION}".encode()
        except OSError:
            raw = (path + CACHE_VERSION).encode()
        return hashlib.sha1(raw).hexdigest()


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE CACHE
# ─────────────────────────────────────────────────────────────────────────────

class FeatureCache:
    def __init__(self, path: str = CACHE_PATH) -> None:
        self.path = path
        self._data: Dict[str, np.ndarray] = {}
        self._load()

    def _load(self) -> None:
        if os.path.exists(self.path):
            try:
                with open(self.path, "rb") as f:
                    obj = pickle.load(f)
                if obj.get("version") == CACHE_VERSION:
                    self._data = obj.get("data", {})
                    print(f"[cache] {len(self._data)} entries → {self.path}")
            except Exception as e:
                print(f"[cache] Could not load: {e}")

    def save(self) -> None:
        try:
            with open(self.path, "wb") as f:
                pickle.dump({"version": CACHE_VERSION, "data": self._data}, f)
        except Exception as e:
            print(f"[cache] Save failed: {e}")

    def get(self, key: str) -> Optional[np.ndarray]:
        return self._data.get(key)

    def put(self, key: str, arr: np.ndarray) -> None:
        self._data[key] = arr


# ─────────────────────────────────────────────────────────────────────────────
# AUDIO DATASET
# ─────────────────────────────────────────────────────────────────────────────

class AudioDataset:
    def __init__(self) -> None:
        self.files:      List[str]            = []
        self.raw:        Optional[np.ndarray] = None
        self.scaled:     Optional[np.ndarray] = None
        self.scaler      = StandardScaler()
        self.embeddings: Dict[str, np.ndarray] = {}
        self.labels:     Optional[np.ndarray]  = None
        self._cache      = FeatureCache()
        self.status      = "idle"
        self.progress    = 0.0
        self.n_done      = 0
        self.n_total     = 0
        self._use_essentia = False
        self._use_openl3   = False

    @staticmethod
    def scan(folders: List[str]) -> List[str]:
        found: List[str] = []
        for folder in folders:
            folder = folder.strip()
            if not folder or not os.path.isdir(folder):
                continue
            for root, _, files in os.walk(folder):
                for fn in sorted(files):
                    if Path(fn).suffix.lower() in AUDIO_EXT:
                        found.append(os.path.join(root, fn))
        return list(dict.fromkeys(found))

    def analyse(self, files: List[str],
                use_essentia: bool = False,
                use_openl3:   bool = False) -> None:
        self.status       = "analysing"
        self.embeddings   = {}
        self.labels       = None
        self.n_total      = len(files)
        self.n_done       = 0
        self._use_essentia = use_essentia
        self._use_openl3   = use_openl3

        valid_files: List[str]         = []
        raw_feats:   List[np.ndarray]  = []

        for i, path in enumerate(files):
            self.n_done   = i
            self.progress = i / max(self.n_total, 1)

            key  = AudioFeatureExtractor.file_key(path)
            feat = self._cache.get(key)

            if feat is None:
                feat = AudioFeatureExtractor.extract(
                    path,
                    use_essentia=use_essentia,
                    use_openl3=use_openl3,
                )
                if feat is not None:
                    self._cache.put(key, feat)

            if feat is not None:
                valid_files.append(path)
                raw_feats.append(feat)

        self._cache.save()
        self.files = valid_files

        if raw_feats:
            self.raw    = np.stack(raw_feats)
            self.scaled = self.scaler.fit_transform(self.raw)
        else:
            self.raw = self.scaled = None

        self.status   = "done"
        self.progress = 1.0
        self.n_done   = len(valid_files)
        print(f"[analysis] Done — {len(valid_files)}/{len(files)} files OK  "
              f"(backend: {AudioFeatureExtractor.backend_name()})")

    # ── Embedding ─────────────────────────────────────────────────────────────
    def embed(self,
              method:      str   = "umap",
              n_dims:      int   = 2,
              n_neighbors: int   = 15,
              min_dist:    float = 0.1,
              perplexity:  float = 30.0) -> Optional[np.ndarray]:

        if self.scaled is None or len(self.scaled) < 4:
            return None

        ck = f"{method}_{n_dims}_{n_neighbors}_{min_dist:.3f}_{perplexity:.1f}"
        if ck in self.embeddings:
            return self.embeddings[ck]

        X = self.scaled
        N = len(X)

        if method == "umap":
            emb = UMAP(
                n_components = n_dims,
                n_neighbors  = min(n_neighbors, N - 1),
                min_dist     = min_dist,
                metric       = "euclidean",
                random_state = 42,
                verbose      = False,
            ).fit_transform(X)

        elif method == "pca":
            emb = PCA(n_components=n_dims, random_state=42).fit_transform(X)

        elif method == "tsne":
            Xr  = (PCA(n_components=min(50, X.shape[1]), random_state=42)
                   .fit_transform(X)) if X.shape[1] > 50 else X
            emb = TSNE(
                n_components = n_dims,
                perplexity   = min(perplexity, (N - 1) / 3.0),
                random_state = 42,
                n_iter       = 1000,
                verbose      = 0,
            ).fit_transform(Xr)

        else:
            return None

        self.embeddings[ck] = emb.astype(np.float32)
        return self.embeddings[ck]

    # ── Clustering ────────────────────────────────────────────────────────────
    def cluster(self,
                method:      str   = "kmeans",
                n_clusters:  int   = 8,
                eps:         float = 0.5,
                min_samples: int   = 3) -> Optional[np.ndarray]:

        if self.scaled is None:
            return None
        X = self.scaled
        n = len(X)

        if method == "kmeans":
            lbl = KMeans(n_clusters=min(n_clusters, n),
                         random_state=42, n_init=10).fit_predict(X)
        elif method == "hierarchical":
            lbl = AgglomerativeClustering(
                n_clusters=min(n_clusters, n), linkage="ward").fit_predict(X)
        elif method == "dbscan":
            lbl = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
        else:
            return None

        self.labels = lbl
        return lbl

    # ── KNN search ────────────────────────────────────────────────────────────
    def knn(self, idx: int, k: int = 10) -> List[Tuple[int, float]]:
        if self.scaled is None or idx >= len(self.scaled):
            return []
        target = self.scaled[idx]
        dists  = np.linalg.norm(self.scaled - target, axis=1).astype(float)
        dists[idx] = np.inf
        order  = np.argsort(dists)[:k]
        return [(int(i), float(dists[i])) for i in order]


# ─────────────────────────────────────────────────────────────────────────────
# PLAYBACK
# ─────────────────────────────────────────────────────────────────────────────

_play_thread: Optional[threading.Thread] = None

def play_file(path: str) -> None:
    global _play_thread
    def _worker() -> None:
        try:
            data, sr = sf.read(path, always_2d=True)
            sd.play(data, sr)
            sd.wait()
        except Exception as e:
            print(f"[playback] {e}")
    stop_playback()
    if _PLAYBACK:
        _play_thread = threading.Thread(target=_worker, daemon=True)
        _play_thread.start()

def stop_playback() -> None:
    if _PLAYBACK:
        try:
            sd.stop()
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────────────────────
# DASH THEME CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

BG      = "#0d1117"
SURFACE = "#161b22"
CARD    = "#1c2128"
BORDER  = "#30363d"
ACCENT  = "#58a6ff"
RED     = "#f85149"
TEXT    = "#e6edf3"
MUTED   = "#8b949e"

_PALETTE = (
    px.colors.qualitative.Bold
    + px.colors.qualitative.Pastel
    + px.colors.qualitative.Set3
    + px.colors.qualitative.Prism
)


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE BUILDERS
# ─────────────────────────────────────────────────────────────────────────────

def _empty_fig(msg: str = "") -> go.Figure:
    return go.Figure(
        layout=go.Layout(
            paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            annotations=[dict(text=msg, showarrow=False,
                              xref="paper", yref="paper", x=0.5, y=0.5,
                              font=dict(color=MUTED, size=14))],
            margin=dict(l=10, r=10, t=10, b=10),
        )
    )


def _build_scatter(
    emb:       np.ndarray,
    labels:    np.ndarray,
    files:     List[str],
    highlight: Optional[List[int]] = None,
    selected:  Optional[int]       = None,
    dims:      int                 = 2,
) -> go.Figure:

    n       = len(files)
    names   = [Path(f).stem        for f in files]
    folders = [Path(f).parent.name for f in files]

    unique_lbl = sorted(set(labels))
    cmap = {
        lbl: (_PALETTE[i % len(_PALETTE)] if lbl >= 0 else "#484f58")
        for i, lbl in enumerate(unique_lbl)
    }

    colors   = [cmap[lbl] for lbl in labels]
    sizes    = [8] * n
    opacs    = [0.80] * n
    symbols  = ["circle"] * n

    if highlight:
        for h in highlight:
            if 0 <= h < n:
                colors[h], sizes[h], opacs[h] = "#ffa657", 12, 1.0

    if selected is not None and 0 <= selected < n:
        colors[selected], sizes[selected], opacs[selected] = RED, 18, 1.0
        symbols[selected] = "star"

    hover = [
        f"<b>{names[i]}</b><br>"
        f"Cluster {labels[i] if labels[i] >= 0 else 'noise'}<br>"
        f"📁 {folders[i]}"
        for i in range(n)
    ]

    ax = dict(showgrid=True, gridcolor=BORDER, showticklabels=False,
              title="", zeroline=False)
    base_layout = go.Layout(
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False, hovermode="closest",
        font=dict(color=TEXT),
    )

    if dims == 3 and emb.shape[1] >= 3:
        trace = go.Scatter3d(
            x=emb[:, 0], y=emb[:, 1], z=emb[:, 2],
            mode="markers",
            marker=dict(size=sizes, color=colors, opacity=opacs,
                        line=dict(width=0)),
            text=hover, hovertemplate="%{text}<extra></extra>",
            customdata=list(range(n)),
        )
        base_layout.update(scene=dict(
            bgcolor=SURFACE,
            xaxis=ax, yaxis=ax, zaxis=ax,
        ))
        return go.Figure(data=[trace], layout=base_layout)
    else:
        trace = go.Scatter(
            x=emb[:, 0], y=emb[:, 1],
            mode="markers",
            marker=dict(size=sizes, color=colors, opacity=opacs,
                        symbol=symbols,
                        line=dict(width=0.5, color="rgba(0,0,0,0.3)")),
            text=hover, hovertemplate="%{text}<extra></extra>",
            customdata=list(range(n)),
        )
        base_layout.update(xaxis=ax, yaxis=ax)
        return go.Figure(data=[trace], layout=base_layout)


# ─────────────────────────────────────────────────────────────────────────────
# LAYOUT HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _card(header, body, **kw) -> dbc.Card:
    return dbc.Card(
        [dbc.CardHeader(header,
                        style={"color": TEXT, "background": CARD,
                               "borderBottom": f"1px solid {BORDER}",
                               "fontSize": "0.82rem", "fontWeight": 600}),
         dbc.CardBody(body, **kw)],
        style={"background": CARD, "border": f"1px solid {BORDER}",
               "borderRadius": "8px", "marginBottom": "10px"},
    )


def _lbl(txt: str) -> html.Label:
    return html.Label(txt, style={"color": MUTED, "fontSize": "0.75rem",
                                   "marginBottom": "2px", "display": "block"})


def _sim_row(idx: int, dist: float, files: List[str]) -> dbc.Card:
    name   = Path(files[idx]).name
    folder = Path(files[idx]).parent.name
    return dbc.Card(
        dbc.CardBody(
            dbc.Row([
                dbc.Col([
                    html.Div(name,
                             style={"fontWeight": 600, "fontSize": "0.78rem",
                                    "overflow": "hidden",
                                    "textOverflow": "ellipsis",
                                    "whiteSpace": "nowrap", "color": TEXT}),
                    html.Small(f"{folder}  ·  Δ {dist:.4f}",
                               style={"color": MUTED, "fontSize": "0.70rem"}),
                ]),
                dbc.Col(
                    dbc.Button("▶", id={"type": "play-sim", "index": idx},
                               color="outline-success", size="sm",
                               disabled=not _PLAYBACK),
                    width="auto",
                ),
            ], align="center"),
            className="py-1 px-2",
        ),
        style={"background": BG, "border": f"1px solid {BORDER}",
               "borderRadius": "6px", "marginBottom": "4px"},
    )


# ─────────────────────────────────────────────────────────────────────────────
# LAYOUT
# ─────────────────────────────────────────────────────────────────────────────

def _backend_badge() -> dbc.Badge:
    if _FLUCOMA:
        label, color = "FluCoMa + librosa", "success"
    elif _ESSENTIA:
        label, color = "librosa + Essentia", "info"
    else:
        label, color = "librosa", "secondary"
    return dbc.Badge(label, color=color,
                     style={"fontSize": "0.72rem", "marginLeft": "8px"})


def build_layout() -> dbc.Container:
    inp_style = {
        "width": "100%", "background": BG, "color": TEXT,
        "border": f"1px solid {BORDER}", "borderRadius": "6px",
        "resize": "vertical",
    }

    return dbc.Container([

        # ── Header ────────────────────────────────────────────────────────────
        dbc.Row([
            dbc.Col([
                html.Span("TimbreScape",
                          style={"color": ACCENT, "fontWeight": 900,
                                 "fontSize": "1.5rem"}),
                html.Span("  timbral similarity explorer",
                          style={"color": MUTED, "fontSize": "0.85rem"}),
                _backend_badge(),
            ], width="auto"),
            dbc.Col([
                dbc.Button("Scan & Analyse", id="btn-analyse",
                           color="primary", size="sm", className="me-2"),
                html.Span(id="status-badge",
                          className="badge bg-secondary align-middle",
                          style={"fontSize": "0.8rem"}),
            ], className="d-flex align-items-center justify-content-end"),
        ], className="py-3 align-items-center",
           style={"borderBottom": f"1px solid {BORDER}",
                  "marginBottom": "12px"}),

        dbc.Row([

            # ── Left sidebar ─────────────────────────────────────────────────
            dbc.Col([

                _card("Audio Folders", [
                    dcc.Textarea(
                        id="folder-input",
                        placeholder="One folder path per line …",
                        style={**inp_style, "height": "90px"},
                    ),
                    html.Small(id="file-count",
                               children="No folders specified",
                               style={"color": MUTED, "marginTop": "4px",
                                      "display": "block"}),
                    html.Hr(style={"borderColor": BORDER, "margin": "8px 0"}),
                    _lbl("Optional extras"),
                    dbc.Checklist(
                        id="extra-features",
                        options=[
                            {"label": f" Essentia richer descriptors"
                                      f"{'  ✓' if _ESSENTIA else '  (pip install essentia)'}",
                             "value": "essentia",
                             "disabled": not _ESSENTIA},
                            {"label": f" openl3 deep embeddings (slow)"
                                      f"{'  ✓' if _OPENL3 else '  (pip install openl3)'}",
                             "value": "openl3",
                             "disabled": not _OPENL3},
                        ],
                        value=[],
                        style={"color": TEXT, "fontSize": "0.78rem"},
                    ),
                ]),

                _card("Embedding", [
                    _lbl("Method"),
                    dcc.Dropdown(
                        id="dr-method",
                        options=[
                            {"label": "UMAP  (recommended)", "value": "umap"},
                            {"label": "PCA  (instant)",       "value": "pca"},
                            {"label": "t-SNE  (detailed)",    "value": "tsne"},
                        ],
                        value="umap", clearable=False, className="mb-2",
                    ),
                    _lbl("View"),
                    dbc.RadioItems(
                        id="dims",
                        options=[{"label": " 2D", "value": 2},
                                  {"label": " 3D", "value": 3}],
                        value=2, inline=True, className="mb-2",
                        style={"color": TEXT, "fontSize": "0.82rem"},
                    ),
                    dbc.Collapse(id="umap-params", is_open=True, children=[
                        _lbl("Neighbours  (local ↔ global)"),
                        dcc.Slider(id="umap-n", min=3, max=50, step=1,
                                   value=15,
                                   marks={3: "3", 15: "15", 30: "30",
                                          50: "50"},
                                   className="mb-1"),
                        _lbl("min_dist  (spread)"),
                        dcc.Slider(id="umap-d", min=0.0, max=0.9, step=0.05,
                                   value=0.1,
                                   marks={0: "0", 0.1: ".1", 0.5: ".5",
                                          0.9: ".9"},
                                   className="mb-1"),
                    ]),
                    dbc.Button("Re-embed", id="btn-embed",
                               color="outline-secondary", size="sm",
                               className="w-100 mt-2"),
                ]),

                _card("Clustering", [
                    _lbl("Algorithm"),
                    dcc.Dropdown(
                        id="cluster-method",
                        options=[
                            {"label": "K-Means",             "value": "kmeans"},
                            {"label": "Hierarchical (Ward)", "value": "hierarchical"},
                            {"label": "DBSCAN (density)",    "value": "dbscan"},
                        ],
                        value="kmeans", clearable=False, className="mb-2",
                    ),
                    html.Div(id="kmeans-params", children=[
                        _lbl("Clusters k"),
                        dcc.Slider(id="n-clusters", min=2, max=32, step=1,
                                   value=8,
                                   marks={2: "2", 8: "8", 16: "16",
                                          32: "32"}),
                    ]),
                    html.Div(id="dbscan-params", style={"display": "none"},
                             children=[
                        _lbl("eps  (neighbourhood radius in feature space)"),
                        dcc.Slider(id="dbscan-eps", min=0.05, max=5.0,
                                   step=0.05, value=0.5,
                                   marks={0.05: ".05", 1: "1", 3: "3",
                                          5: "5"}),
                        _lbl("min_samples"),
                        dcc.Slider(id="dbscan-ms", min=1, max=20, step=1,
                                   value=3,
                                   marks={1: "1", 3: "3", 10: "10",
                                          20: "20"}),
                    ]),
                    dbc.Button("Re-cluster", id="btn-cluster",
                               color="outline-secondary", size="sm",
                               className="w-100 mt-2"),
                ]),

            ], width=3,
               style={"overflowY": "auto", "maxHeight": "92vh",
                      "paddingRight": "6px"}),

            # ── Centre: scatter + playback bar ────────────────────────────────
            dbc.Col([
                dcc.Graph(
                    id="scatter",
                    style={"height": "68vh"},
                    config={
                        "displayModeBar": True,
                        "scrollZoom":     True,
                        "toImageButtonOptions": {"format": "svg", "scale": 2},
                        "modeBarButtonsToAdd": ["lasso2d", "select2d"],
                    },
                    figure=_empty_fig("Add folders → Scan & Analyse"),
                ),
                dbc.Card(
                    dbc.CardBody(
                        dbc.Row([
                            dbc.Col([
                                html.Div(id="sel-name",
                                         children="No file selected",
                                         style={"fontWeight": 700,
                                                "color": TEXT,
                                                "fontSize": "0.88rem",
                                                "overflow": "hidden",
                                                "textOverflow": "ellipsis",
                                                "whiteSpace": "nowrap"}),
                                html.Small(id="sel-info",
                                           style={"color": MUTED,
                                                  "fontSize": "0.75rem"}),
                            ]),
                            dbc.Col([
                                dbc.Button("▶ Play", id="btn-play",
                                           color="success", size="sm",
                                           className="me-1",
                                           disabled=not _PLAYBACK),
                                dbc.Button("■ Stop", id="btn-stop",
                                           color="danger", size="sm",
                                           disabled=not _PLAYBACK),
                            ], width="auto"),
                        ], align="center"),
                        className="py-2",
                    ),
                    style={"background": CARD,
                           "border": f"1px solid {BORDER}",
                           "marginTop": "8px", "borderRadius": "8px"},
                ),
            ], width=6),

            # ── Right: similar files + export ────────────────────────────────
            dbc.Col([
                _card(
                    [html.Span("Similar Files "),
                     dbc.Badge("0", id="sim-count", color="primary",
                               style={"fontSize": "0.75rem"})],
                    [
                        _lbl("Show N neighbours"),
                        dcc.Slider(id="k-similar", min=3, max=40, step=1,
                                   value=10,
                                   marks={3: "3", 10: "10", 20: "20",
                                          40: "40"},
                                   className="mb-3"),
                        html.Div(
                            id="similar-list",
                            children=[
                                html.P(
                                    "Click any point in the scatter plot to "
                                    "find timbral neighbours",
                                    style={"color": MUTED, "fontSize": "0.82rem"},
                                )
                            ],
                            style={"maxHeight": "50vh", "overflowY": "auto"},
                        ),
                    ],
                    style={"padding": "10px"},
                ),

                _card("Export", [
                    dbc.Button("Export similar files (.txt)",
                               id="btn-exp-sim", size="sm",
                               color="outline-primary",
                               className="w-100 mb-2"),
                    dcc.Download(id="dl-similar"),
                    dbc.Button("Export all features (.csv)",
                               id="btn-exp-csv", size="sm",
                               color="outline-secondary",
                               className="w-100"),
                    dcc.Download(id="dl-csv"),
                ]),
            ], width=3,
               style={"overflowY": "auto", "maxHeight": "92vh",
                      "paddingLeft": "6px"}),
        ]),

        # ── Hidden stores + polling interval ──────────────────────────────────
        dcc.Store(id="store-sel",  data=None),
        dcc.Store(id="store-sim",  data=[]),
        dcc.Interval(id="poll",    interval=700, n_intervals=0),

    ], fluid=True,
       style={"background": BG, "minHeight": "100vh", "color": TEXT,
              "fontFamily":
              "-apple-system, BlinkMacSystemFont, 'Segoe UI', monospace"})


# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL STATE
# ─────────────────────────────────────────────────────────────────────────────

ds = AudioDataset()
_analyse_thread: Optional[threading.Thread] = None


# ─────────────────────────────────────────────────────────────────────────────
# CALLBACKS
# ─────────────────────────────────────────────────────────────────────────────

def register_callbacks(app: dash.Dash) -> None:

    # ── File count preview ────────────────────────────────────────────────────
    @app.callback(
        Output("file-count", "children"),
        Input("folder-input", "value"),
    )
    def preview_count(txt):
        if not txt:
            return "No folders specified"
        folders = [l.strip() for l in txt.splitlines() if l.strip()]
        return f"{len(AudioDataset.scan(folders))} audio files found"

    # ── Toggle UMAP params ────────────────────────────────────────────────────
    @app.callback(Output("umap-params", "is_open"), Input("dr-method", "value"))
    def toggle_umap(m):
        return m == "umap"

    # ── Toggle cluster params ─────────────────────────────────────────────────
    @app.callback(
        Output("kmeans-params", "style"),
        Output("dbscan-params", "style"),
        Input("cluster-method", "value"),
    )
    def toggle_cluster(m):
        show, hide = {"display": "block"}, {"display": "none"}
        return (show, hide) if m != "dbscan" else (hide, show)

    # ── Start analysis ────────────────────────────────────────────────────────
    @app.callback(
        Output("status-badge", "children"),
        Output("status-badge", "color"),
        Input("btn-analyse", "n_clicks"),
        State("folder-input",   "value"),
        State("extra-features", "value"),
        prevent_initial_call=True,
    )
    def start_analyse(_, folders_txt, extra):
        global _analyse_thread
        if not folders_txt:
            return "No folders specified", "danger"
        folders = [l.strip() for l in folders_txt.splitlines() if l.strip()]
        files   = AudioDataset.scan(folders)
        if not files:
            return "No audio files found", "warning"

        use_ess = "essentia" in (extra or [])
        use_l3  = "openl3"   in (extra or [])

        def _run():
            ds.analyse(files, use_essentia=use_ess, use_openl3=use_l3)

        _analyse_thread = threading.Thread(target=_run, daemon=True)
        _analyse_thread.start()
        return f"Analysing 0/{len(files)} …", "warning"

    # ── Poll ──────────────────────────────────────────────────────────────────
    @app.callback(
        Output("status-badge", "children", allow_duplicate=True),
        Output("status-badge", "color",    allow_duplicate=True),
        Input("poll", "n_intervals"),
        prevent_initial_call=True,
    )
    def poll(_):
        if ds.status == "analysing":
            return f"Analysing {ds.n_done}/{ds.n_total} …", "warning"
        if ds.status == "done":
            return f"{len(ds.files)} files ready", "success"
        return "idle", "secondary"

    # ── Render scatter ────────────────────────────────────────────────────────
    @app.callback(
        Output("scatter",   "figure"),
        Output("store-sel", "data",   allow_duplicate=True),
        Output("store-sim", "data",   allow_duplicate=True),
        Input("btn-embed",   "n_clicks"),
        Input("btn-cluster", "n_clicks"),
        Input("poll",        "n_intervals"),
        State("dr-method",      "value"),
        State("dims",           "value"),
        State("umap-n",         "value"),
        State("umap-d",         "value"),
        State("cluster-method", "value"),
        State("n-clusters",     "value"),
        State("dbscan-eps",     "value"),
        State("dbscan-ms",      "value"),
        State("store-sel",      "data"),
        State("store-sim",      "data"),
        prevent_initial_call=True,
    )
    def render(ne, nc, ni, dr, dims, un, ud, cm, nk, eps, ms, sel, sim):
        if ds.status != "done" or ds.scaled is None:
            msg = (f"Analysing … {ds.n_done}/{ds.n_total}"
                   if ds.status == "analysing"
                   else "Add folders → Scan & Analyse")
            return _empty_fig(msg), no_update, no_update

        emb = ds.embed(method=dr, n_dims=dims or 2,
                       n_neighbors=un or 15, min_dist=ud or 0.1)
        if emb is None:
            return _empty_fig("Embedding failed"), no_update, no_update

        if ds.labels is None or ctx.triggered_id == "btn-cluster":
            ds.cluster(method=cm, n_clusters=nk or 8,
                       eps=eps or 0.5, min_samples=ms or 3)

        labels    = (ds.labels if ds.labels is not None
                     else np.zeros(len(ds.files), dtype=int))
        highlight = [i for i, _ in (sim or [])]
        fig       = _build_scatter(emb, labels, ds.files,
                                    highlight=highlight,
                                    selected=sel,
                                    dims=dims or 2)
        return fig, no_update, no_update

    # ── Click point ───────────────────────────────────────────────────────────
    @app.callback(
        Output("store-sel",    "data"),
        Output("store-sim",    "data"),
        Output("sel-name",     "children"),
        Output("sel-info",     "children"),
        Output("similar-list", "children"),
        Output("sim-count",    "children"),
        Input("scatter", "clickData"),
        State("k-similar", "value"),
        prevent_initial_call=True,
    )
    def on_click(click_data, k):
        if not click_data or ds.scaled is None:
            return (no_update,) * 6
        pt  = click_data["points"][0]
        idx = pt.get("customdata")
        if idx is None or idx >= len(ds.files):
            return (no_update,) * 6

        path = ds.files[idx]
        name = Path(path).name
        try:
            info     = sf.info(path)
            info_str = (f"{Path(path).parent}  ·  "
                        f"{info.samplerate} Hz  ·  "
                        f"{info.channels}ch  ·  "
                        f"{info.duration:.1f}s")
        except Exception:
            info_str = str(Path(path).parent)

        sims  = ds.knn(idx, k=k or 10)
        cards = [_sim_row(i, d, ds.files) for i, d in sims]
        return idx, sims, name, info_str, cards, str(len(sims))

    # ── k-slider change ────────────────────────────────────────────────────────
    @app.callback(
        Output("store-sim",    "data",     allow_duplicate=True),
        Output("similar-list", "children", allow_duplicate=True),
        Output("sim-count",    "children", allow_duplicate=True),
        Input("k-similar",  "value"),
        State("store-sel",  "data"),
        prevent_initial_call=True,
    )
    def update_k(k, sel):
        if sel is None or ds.scaled is None:
            return no_update, no_update, no_update
        sims  = ds.knn(sel, k=k or 10)
        cards = [_sim_row(i, d, ds.files) for i, d in sims]
        return sims, cards, str(len(sims))

    # ── Play selected ─────────────────────────────────────────────────────────
    @app.callback(
        Output("btn-play", "n_clicks"),
        Input("btn-play",  "n_clicks"),
        State("store-sel", "data"),
        prevent_initial_call=True,
    )
    def play_sel(_, sel):
        if sel is not None and sel < len(ds.files):
            play_file(ds.files[sel])
        return no_update

    @app.callback(
        Output("btn-stop", "n_clicks"),
        Input("btn-stop",  "n_clicks"),
        prevent_initial_call=True,
    )
    def stop_sel(_):
        stop_playback()
        return no_update

    # ── Play similar ──────────────────────────────────────────────────────────
    @app.callback(
        Output("similar-list", "children", allow_duplicate=True),
        Input({"type": "play-sim", "index": ALL}, "n_clicks"),
        State({"type": "play-sim", "index": ALL}, "id"),
        State("store-sel",  "data"),
        State("k-similar",  "value"),
        prevent_initial_call=True,
    )
    def play_sim_btn(clicks, ids, sel, k):
        triggered = ctx.triggered_id
        if not triggered or not any(c for c in (clicks or []) if c):
            return no_update
        idx = triggered["index"]
        if 0 <= idx < len(ds.files):
            play_file(ds.files[idx])
        if sel is not None and ds.scaled is not None:
            sims = ds.knn(sel, k=k or 10)
            return [_sim_row(i, d, ds.files) for i, d in sims]
        return no_update

    # ── Export: similar list ──────────────────────────────────────────────────
    @app.callback(
        Output("dl-similar", "data"),
        Input("btn-exp-sim", "n_clicks"),
        State("store-sel",   "data"),
        State("store-sim",   "data"),
        prevent_initial_call=True,
    )
    def export_sim(_, sel, sim):
        if sel is None or not sim:
            return no_update
        lines = [ds.files[sel]] + [ds.files[i] for i, _ in sim]
        return dict(content="\n".join(lines), filename="similar_files.txt")

    # ── Export: features CSV ──────────────────────────────────────────────────
    @app.callback(
        Output("dl-csv",     "data"),
        Input("btn-exp-csv", "n_clicks"),
        prevent_initial_call=True,
    )
    def export_csv(_):
        if ds.raw is None:
            return no_update
        buf    = io.StringIO()
        writer = csv.writer(buf)
        names  = AudioFeatureExtractor.feature_names(
            use_essentia=ds._use_essentia,
            use_openl3=ds._use_openl3,
        )
        writer.writerow(["file"] + names + ["cluster"])
        for i, path in enumerate(ds.files):
            lbl = int(ds.labels[i]) if ds.labels is not None else -1
            writer.writerow([path] + list(ds.raw[i]) + [lbl])
        return dict(content=buf.getvalue(),
                    filename="timbrescape_features.csv")


# ─────────────────────────────────────────────────────────────────────────────
# APP FACTORY
# ─────────────────────────────────────────────────────────────────────────────

def create_app() -> dash.Dash:
    app = dash.Dash(
        __name__,
        external_stylesheets=[dbc.themes.DARKLY],
        suppress_callback_exceptions=True,
        title="TimbreScape",
    )
    app.layout = build_layout()
    register_callbacks(app)
    return app


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import webbrowser

    cli_folders = sys.argv[1:]
    if cli_folders:
        found = AudioDataset.scan(cli_folders)
        print(f"\n[CLI] Found {len(found)} audio files in provided folders.")

    port = 8050
    url  = f"http://127.0.0.1:{port}"

    app = create_app()

    # Pre-populate folder textarea from CLI args
    if cli_folders:
        _initial = "\n".join(cli_folders)

        @app.callback(
            Output("folder-input", "value"),
            Input("poll", "n_intervals"),
        )
        def _prefill(n):
            return _initial if n == 1 else no_update

    _fc_tools = ("fluid-mfcc, fluid-chroma, fluid-spectralshape,\n"
                 "║              fluid-melbands, fluid-loudness, fluid-pitch,\n"
                 "║              fluid-onsetsfeature, fluid-stats  →  544 dims")
    flucoma_status = (
        f"available ✓\n║              {_fc_tools}"
        if _FLUCOMA
        else "NOT found — install from https://www.flucoma.org/download/\n"
             "║              then add the CLI bin folder to your PATH"
    )

    print(f"""
╔═══════════════════════════════════════════════════════════════╗
║             TimbreScape — Timbral Similarity Explorer         ║
╠═══════════════════════════════════════════════════════════════╣
║  URL  →  {url:<53} ║
╠═══════════════════════════════════════════════════════════════╣
║  Feature backends                                             ║
║  FluCoMa CLI : {flucoma_status[:47]:<47} ║
║  Essentia    : {"available ✓" if _ESSENTIA else "pip install essentia":<47} ║
║  openl3      : {"available ✓" if _OPENL3   else "pip install openl3  (deep embeddings)":<47} ║
║  librosa     : always active (chroma, rhythm, fallback)       ║
╠═══════════════════════════════════════════════════════════════╣
║  Playback    : {"sounddevice ✓" if _PLAYBACK else "pip install sounddevice":<47} ║
║  Cache       : ~/.timbrescape_cache.pkl                       ║
╚═══════════════════════════════════════════════════════════════╝
""")

    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(debug=False, host="127.0.0.1", port=port)
