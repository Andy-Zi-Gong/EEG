#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Portable AttnSleep supervised reference for the JBHI Sleep-EDF SC revision.

Scope and contract
------------------
This is a *standalone* training/scoring-feature entry for the official
AttnSleep main model on the Sleep-EDF SC (sleep-cassette) cohort.  It adds no
change to any existing repository file.  The only code imported from the
official repository is ``model/model.py``'s ``AttnSleep`` class through the
parameterised ``--attnsleep-root``.  The official code is MIT licensed
(Copyright (c) 2020 Emadeldeen Eldele) and is not vendored here.

Verified official code contract (2026-11-25)
--------------------------------------------
* ``model/model.py`` SHA-256
  ``fb44fba2ddbfeb77b4bf6244df888ff519d81caefcf9bd24b1cb636d0143d211``
  (identical in the local reference checkout and on the XDU cluster).
* ``AttnSleep()`` takes no arguments, expects ``x`` of shape
  ``(B, 1, 3000)`` (single lead, 30 s, native 100 Hz), and returns
  ``(B, 5)``.  The pre-classifier representation is the flattened input to
  ``self.fc``: 2400 = 80 x 30 features.  ``self.fc`` is ``Linear(2400, 5)``.
* ``LICENSE`` SHA-256
  ``458482c752c6d347bc7ee06327074143a8bac68ef136655f6cc5453c8f0d2ce0``.
  It is the MIT license, Copyright (c) 2020 Emadeldeen Eldele.

Data contract
-------------
The plan (schema ``sit-jbhi-attnsleep-sc-plan-v1``) identifies 12 training and
4 validation subjects out of the frozen 16 Sleep-EDF SC subjects
``12,16,18,20,44,51,54,56,60,64,67,72,73,75,80,81``.  The other 29 SC subjects
are never named, opened, or scored by this script.  Each subject contributes
night 1 and night 2, i.e. 24 training nights and 8 validation nights.

Signals are read directly from the public PSG EDF with MNE (the cluster's
``anysleep`` environment has MNE, torch, NumPy and SciPy; pyedflib and pandas
are not required).  Only the exact channel ``EEG Fpz-Cz`` is selected.  The
native sampling rate must be exactly 100 Hz and every complete 30 s epoch must
contain exactly 3000 samples.  There is **no resampling**, no band-pass filter,
no per-epoch standardisation, and no cross-epoch operation.  Epochs are on the
PSG's own ``[i*30, (i+1)*30)`` grid, so they are in-place with the existing
200 Hz SIT-JEPA cache at the same 30 s epoch positions. The official
``prepare_physionet.py`` uses ``Raw.to_data_frame`` with MNE's default EEG
scaling to microvolts. Here ``Raw.get_data`` returns volts and the selected
EEG samples are multiplied by 1e6 before converting to float32.

Hypnogram alignment is explicit and reproducible.  MNE
``read_annotations`` supplies the EDF+ TAL onsets/durations; the plan supplies
``annotation_offset_s`` (0.0 for this frozen cohort).  For each PSG epoch the
annotation must cover the epoch to within 1 ms and must be unique.  Stage text
mapping is the official mapping: ``W=0, N1=1, N2=2, N3=3`` (both
``Sleep stage 3`` and ``Sleep stage 4``), ``REM=4``, while
``Sleep stage ?`` and ``Movement time`` become ``-1``.  Epochs that are gaps,
partial, ambiguous, movement, or unknown become ``-1`` and are never used as
training rows.  The script checks the plan's per-night ``N``, ``n_scorable``,
``stages_sha256`` (SHA-256 of the full int8 vector, -1 = unused) and both EDF
file SHAs before any training row is built.  A mismatch fails closed.

Training recipe (official values, deviations explicit)
-------------------------------------------------------
* Model: official ``AttnSleep()``; official ``weights_init_normal`` applied to
  Conv1d and BatchNorm1d.
* Optimiser: Adam, lr 1e-3, weight_decay 1e-3, amsgrad=True.
* Loss: weighted cross entropy.  The official Sleep-EDF-20 ``mu`` constants
  and ``calc_class_weight`` formula are used, but class counts are taken from
  the training split only (the official loader pooled train+test counts; that
  is deliberately not copied because validation labels must not influence
  training).
* Batch size 128, 100 epochs, learning rate dropped to 1e-4 after 10 epochs.
* Selection: validation loss (min).  This is a deliberate correction to the
  official trainer, which selected max validation accuracy while its
  "validation" fold was the evaluation fold.  Here validation is a hard,
  subject-disjoint split.  ``--select-metric`` can be changed to
  ``val_accuracy`` or ``val_macro_f1``; the default is the proper scoring rule.
* No sleep-period edge trimming: every scorable epoch is used.  The official
  preparation trimmed 60 all-Wake epochs around the first/last sleep epoch;
  the plan's counts are the full scorable grid, so trimming is not applied.
* Seed 20261120 is fixed by the plan and CLI; deterministic CuDNN/cuBLAS is
  requested and recorded.
* The best checkpoint is a pure ``state_dict`` plus a JSON parameter record.

Modes
-----
``--check``
    No model training.  Validates the environment, official model/licence,
    plan schema and hashes, each EDF's SHA/header/native rate/channel, each
    decoded label vector's N/n_scorable/stage hash, and the subject split.
    Writes an optional JSON report.

``--synthetic-check``
    Fully synthetic (CPU is enough).  Imports the official model, runs a
    forward/backward pass, checks every trainable gradient, checks the
    pre-classifier feature hook (2400-d) and checks the stage mapping and
    stage-vector digest.  No real data is opened.

``--train``
    Runs the full subject-disjoint training and writes the best pure
    ``state_dict``, best metrics, data provenance, recipe and run manifest.

``--extract-representation``
    Loads a best checkpoint, reads only the requested split (default:
    ``train``), and writes per-night pre-classifier pooled/flattened features
    (2400-d) with original epoch indices and *no labels*.  This is the method
    for local ridge/scoring extraction.  Reading the validation split requires
    an explicit ``--acknowledge-holdout-read``; even then no stage labels are
    written.

Examples
--------
Environment/model/plan data check on the cluster::

    $HOME/venvs/anysleep/bin/python -u sit_jbhi_attnsleep_train.py \
      --check --require-cuda \
      --plan train_plan.json \
      --plan-sha256 b9848db6d486685622836dae913e8e10982ec654c3d669f3cbe95b2d5d4ecaec \
      --sc-root $HOME/data/sleep-edf/sleep-cassette \
      --attnsleep-root $HOME/code/AttnSleep

Train in one GPU job::

    $HOME/venvs/anysleep/bin/python -u sit_jbhi_attnsleep_train.py \
      --train --device cuda --require-cuda \
      --plan train_plan.json --sc-root $HOME/data/sleep-edf/sleep-cassette \
      --attnsleep-root $HOME/code/AttnSleep \
      --out $HOME/runs/attnsleep_sc_20261125

Synthetic self-check (no data)::

    python -B sit_jbhi_attnsleep_train.py --synthetic-check \
      --attnsleep-root /path/to/AttnSleep

Extract training-side features for local scoring (no held-out open)::

    python -u sit_jbhi_attnsleep_train.py --extract-representation \
      --plan train_plan.json --sc-root ... --attnsleep-root ... \
      --checkpoint $HOME/runs/attnsleep_sc_20261125/best_state_dict.pt \
      --out $HOME/runs/attnsleep_sc_20261125/features_train --split train
"""

from __future__ import print_function

import argparse
import datetime
import hashlib
import importlib.util
import inspect
import json
import logging
import math
import os
import random
import re
import sys
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# CuBLAS needs this for deterministic fp32 matmuls when CUDA is used.  Setting
# it before torch initialises CUDA is important.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

PLAN_SCHEMA = "sit-jbhi-attnsleep-sc-plan-v1"
RUN_SCHEMA = "sit-jbhi-attnsleep-sc-run-v1"
CHECK_SCHEMA = "sit-jbhi-attnsleep-sc-check-v1"
FEATURE_SCHEMA = "sit-jbhi-attnsleep-sc-features-v1"

COHORT_ID = "Q1SC01"
SEED = 20261120
ALLOWED_SUBJECTS = (
    "12", "16", "18", "20", "44", "51", "54", "56",
    "60", "64", "67", "72", "73", "75", "80", "81",
)
TRAIN_SUBJECT_COUNT = 12
VAL_SUBJECT_COUNT = 4
N_NIGHTS = 32

LEAD = "EEG Fpz-Cz"
NATIVE_FS_HZ = 100.0
EPOCH_SECONDS = 30
SAMPLES_PER_EPOCH = 3000
SAMPLE_COUNT = SAMPLES_PER_EPOCH
N_CLASSES = 5
STAGE_NAMES = ("W", "N1", "N2", "N3", "REM")
N_UNUSED = -1

# The published AttnSleep forward pass leaves exactly these parameters out of
# the autograd graph.  ``MultiHeadedAttention.forward`` reshapes ``query``
# directly and applies only ``convs[1]`` (key) and ``convs[2]`` (value); the
# first causal conv is never called.  In ``EncoderLayer.forward`` the first
# ``SublayerOutput`` evaluates ``norm(query)`` but its lambda ignores that
# argument and reuses ``query``, so that LayerNorm's affine parameters also
# receive no gradient.  They are kept in the official state_dict and are not
# modified; this is an architecture fact, not a training failure.
_UNUSED_PARAM_PATTERNS = (
    re.compile(r"^tce\.layers\.\d+\.self_attn\.convs\.0\.(weight|bias)$"),
    re.compile(r"^tce\.layers\.\d+\.sublayer_output\.0\.norm\.(a_2|b_2)$"),
)
_UNUSED_PARAM_REASON = (
    "published forward uses self_attn.convs[1:3] only, and the first "
    "SublayerOutput normalises a tensor that its lambda does not consume"
)

EXPECTED_MODEL_SHA256 = (
    "fb44fba2ddbfeb77b4bf6244df888ff519d81caefcf9bd24b1cb636d0143d211"
)
EXPECTED_LICENSE_SHA256 = (
    "458482c752c6d347bc7ee06327074143a8bac68ef136655f6cc5453c8f0d2ce0"
)

# The official annotation mapping (prepare_physionet.py) plus harmless aliases
# used by MNE/EDF+ variants.  Values are the frozen five-class codes.
_STAGE_MAP = {
    "sleep stage w": (0, "stage"),
    "sleep stage 1": (1, "stage"),
    "sleep stage 2": (2, "stage"),
    "sleep stage 3": (3, "stage"),
    "sleep stage 4": (3, "stage"),
    "sleep stage r": (4, "stage"),
    "sleep stage rem": (4, "stage"),
    "sleep stage ?": (-1, "unknown"),
    "movement time": (-1, "movement"),
    "w": (0, "stage"),
    "n1": (1, "stage"),
    "n2": (2, "stage"),
    "n3": (3, "stage"),
    "rem": (4, "stage"),
    "r": (4, "stage"),
    "?": (-1, "unknown"),
}

_PSG_RE = re.compile(r"^SC4(\d{2})([12])([A-Z0-9]{2})-PSG\.edf$", re.IGNORECASE)
_HYP_RE = re.compile(r"^SC4(\d{2})([12])([A-Z0-9]{2})-Hypnogram\.edf$", re.IGNORECASE)
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_SUBJECT_RE = re.compile(r"^\d{1,2}$")

_ALLOWED_PLAN_KEYS = {
    "schema", "seed", "cohort", "train_subjects", "val_subjects", "nights",
    "validation_sampling", "cache_manifest_sha256", "cohort_digest",
    "epoch_seconds", "lead", "native_fs_hz",
}
_ALLOWED_NIGHT_KEYS = {
    "subject", "night", "psg", "hypnogram", "N", "n_scorable",
    "source_sha256", "hypnogram_sha256", "stages_sha256",
    "annotation_offset_s",
}
_TOLERANCE = 1e-3  # 1 ms, the same boundary tolerance as the frozen aligner


# --------------------------------------------------------------------------- #
# Errors and small utilities
# --------------------------------------------------------------------------- #


class SitError(RuntimeError):
    """Stable-code failure with a JSON-serialisable detail block."""

    exit_code = 1

    def __init__(self, code, message, detail=None):
        RuntimeError.__init__(self, "%s: %s" % (code, message))
        self.code = str(code)
        self.message = str(message)
        self.detail = dict(detail or {})

    def to_dict(self):
        return {
            "status": "FAILED",
            "code": self.code,
            "message": self.message,
            "detail": self.detail,
        }


class PlanError(SitError):
    exit_code = 2


class EnvError(SitError):
    exit_code = 2


class ModelError(SitError):
    exit_code = 4


class DataError(SitError):
    exit_code = 3


class TrainError(SitError):
    exit_code = 5


class ExtractError(SitError):
    exit_code = 6


def _utc_now():
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (set, tuple)):
        return list(value)
    raise TypeError("not JSON serialisable: %r" % (type(value),))


def _atomic_write_json(path, payload):
    directory = os.path.dirname(os.path.abspath(path))
    if directory and not os.path.isdir(directory):
        os.makedirs(directory)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=_json_default)
    os.replace(tmp, path)


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array_int8(array):
    return hashlib.sha256(
        np.ascontiguousarray(np.asarray(array, dtype=np.int8)).tobytes()
    ).hexdigest()


def _require(condition, code, message, **detail):
    if not condition:
        raise PlanError(code, message, detail)


def _hex64(value, field, code):
    text = str(value or "").strip()
    if not _HEX64_RE.match(text):
        raise PlanError(code, "%s is not a 64-hex SHA-256" % (field,), {field: text})
    return text.lower()


def _as_int(value, field, code):
    if isinstance(value, bool):
        raise PlanError(code, "%s must be an integer, not bool" % (field,), {field: value})
    try:
        return int(value)
    except (TypeError, ValueError):
        raise PlanError(code, "%s is not an integer" % (field,), {field: value})


def _as_finite_float(value, field, code):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise PlanError(code, "%s is not a number" % (field,), {field: value})
    if not math.isfinite(number):
        raise PlanError(code, "%s is not finite" % (field,), {field: value})
    return number


def _normalise_subject(value, field="subject"):
    if isinstance(value, bool):
        raise PlanError("P_SUBJECT", "%s must be a string/integer, not bool" % (field,))
    text = str(value).strip()
    if not _SUBJECT_RE.match(text):
        raise PlanError(
            "P_SUBJECT", "%s is not a one/two-digit subject id" % (field,),
            {field: text},
        )
    return str(int(text))


def _normalise_night(value):
    text = str(value).strip().lower()
    if text in ("1", "n1", "night1", "night 1"):
        return "n1"
    if text in ("2", "n2", "night2", "night 2"):
        return "n2"
    raise PlanError("P_NIGHT", "night must be n1 or n2", {"night": value})


def _safe_name(name, field):
    text = str(name or "").strip()
    if not text or os.path.basename(text) != text:
        raise PlanError("P_FILENAME", "%s must be a bare filename" % (field,), {field: text})
    if "/" in text or "\\" in text or text in (".", ".."):
        raise PlanError("P_FILENAME", "%s must not contain a path" % (field,), {field: text})
    return text


def _check_night_filename(name, subject, night, kind):
    regex = _PSG_RE if kind == "psg" else _HYP_RE
    match = regex.match(name)
    if match is None:
        raise PlanError(
            "P_FILENAME_PATTERN",
            "%s does not match the Sleep-EDF SC %s pattern" % (name, kind),
            {"filename": name, "subject": subject, "night": night, "kind": kind},
        )
    if int(match.group(1)) != int(subject):
        raise PlanError(
            "P_FILENAME_SUBJECT",
            "%s does not encode subject %s" % (name, subject),
            {"filename": name, "subject": subject},
        )
    if match.group(2) != night[-1]:
        raise PlanError(
            "P_FILENAME_NIGHT",
            "%s does not encode night %s" % (name, night),
            {"filename": name, "night": night},
        )


def _resolve_under(root, name):
    root_abs = os.path.realpath(os.path.abspath(os.path.expanduser(str(root))))
    if not os.path.isdir(root_abs):
        raise DataError("D_ROOT", "SC root is not a directory", {"root": root_abs})
    target = os.path.realpath(os.path.join(root_abs, name))
    try:
        common = os.path.commonpath([root_abs, target])
    except ValueError:
        common = ""
    if common != root_abs:
        raise DataError(
            "D_PATH_ESCAPE", "resolved path escapes the SC root",
            {"root": root_abs, "name": name, "resolved": target},
        )
    if not os.path.isfile(target):
        raise DataError(
            "D_MISSING", "required EDF is missing", {"path": target, "name": name},
        )
    return target


# --------------------------------------------------------------------------- #
# Plan
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class NightSpec:
    subject: str
    night: str
    psg: str
    hypnogram: str
    N: int
    n_scorable: int
    source_sha256: str
    hypnogram_sha256: str
    stages_sha256: str
    annotation_offset_s: float

    @property
    def key(self):
        return (self.subject, self.night)

    def to_dict(self):
        return {
            "subject": self.subject,
            "night": self.night,
            "psg": self.psg,
            "hypnogram": self.hypnogram,
            "N": self.N,
            "n_scorable": self.n_scorable,
            "source_sha256": self.source_sha256,
            "hypnogram_sha256": self.hypnogram_sha256,
            "stages_sha256": self.stages_sha256,
            "annotation_offset_s": self.annotation_offset_s,
        }


@dataclass(frozen=True)
class Plan:
    path: str
    sha256: str
    cohort: str
    seed: int
    train_subjects: Tuple[str, ...]
    val_subjects: Tuple[str, ...]
    nights: Tuple[NightSpec, ...]
    raw: Dict[str, Any]

    def split_of(self, subject):
        subject = str(subject)
        if subject in self.train_subjects:
            return "train"
        if subject in self.val_subjects:
            return "val"
        raise PlanError(
            "P_SUBJECT_OUTSIDE", "subject is neither training nor validation",
            {"subject": subject},
        )

    def nights_for(self, split):
        allowed = set(self.train_subjects if split == "train" else self.val_subjects)
        return tuple(night for night in self.nights if night.subject in allowed)

    def summary(self):
        train_nights = self.nights_for("train")
        val_nights = self.nights_for("val")
        return {
            "path": self.path,
            "sha256": self.sha256,
            "schema": PLAN_SCHEMA,
            "cohort": self.cohort,
            "seed": self.seed,
            "train_subjects": list(self.train_subjects),
            "val_subjects": list(self.val_subjects),
            "n_subjects": len(set(self.train_subjects) | set(self.val_subjects)),
            "n_nights": len(self.nights),
            "train": {
                "n_subjects": len(self.train_subjects),
                "n_nights": len(train_nights),
                "n_epochs": sum(item.N for item in train_nights),
                "n_scorable": sum(item.n_scorable for item in train_nights),
            },
            "val": {
                "n_subjects": len(self.val_subjects),
                "n_nights": len(val_nights),
                "n_epochs": sum(item.N for item in val_nights),
                "n_scorable": sum(item.n_scorable for item in val_nights),
            },
        }


def validate_plan_dict(data, *, path="<memory>", sha256="0" * 64):
    if not isinstance(data, dict):
        raise PlanError("P_OBJECT", "plan must be a JSON object")
    unknown = sorted(set(data) - _ALLOWED_PLAN_KEYS)
    if unknown:
        raise PlanError(
            "P_UNKNOWN_KEY", "plan has keys outside the frozen schema",
            {"unknown": unknown, "allowed": sorted(_ALLOWED_PLAN_KEYS)},
        )
    if str(data.get("schema")) != PLAN_SCHEMA:
        raise PlanError(
            "P_SCHEMA", "plan schema mismatch",
            {"expected": PLAN_SCHEMA, "actual": data.get("schema")},
        )
    seed = _as_int(data.get("seed"), "seed", "P_SEED")
    if seed != SEED:
        raise PlanError(
            "P_SEED", "plan seed is not the frozen seed", {"expected": SEED, "actual": seed},
        )
    cohort = str(data.get("cohort") or "").strip()
    if cohort != COHORT_ID:
        raise PlanError(
            "P_COHORT", "plan cohort is not the frozen cohort",
            {"expected": COHORT_ID, "actual": cohort},
        )
    if data.get("epoch_seconds") is not None and _as_int(
        data.get("epoch_seconds"), "epoch_seconds", "P_EPOCH"
    ) != EPOCH_SECONDS:
        raise PlanError(
            "P_EPOCH", "plan epoch_seconds is not 30", {"actual": data.get("epoch_seconds")},
        )
    if data.get("native_fs_hz") is not None and abs(
        _as_finite_float(data.get("native_fs_hz"), "native_fs_hz", "P_FS") - NATIVE_FS_HZ
    ) > 1e-9:
        raise PlanError(
            "P_FS", "plan native_fs_hz is not 100", {"actual": data.get("native_fs_hz")},
        )
    if data.get("lead") is not None and str(data.get("lead")).strip() != LEAD:
        raise PlanError(
            "P_LEAD", "plan lead is not EEG Fpz-Cz", {"actual": data.get("lead")},
        )
    for key in ("cache_manifest_sha256", "cohort_digest"):
        if key in data and data[key] not in (None, ""):
            _hex64(data[key], key, "P_DIGEST")

    def subject_list(raw, field, expected_count):
        if not isinstance(raw, (list, tuple)):
            raise PlanError("P_SUBJECTS", "%s must be a list" % (field,))
        values = [_normalise_subject(item, field) for item in raw]
        if len(values) != expected_count:
            raise PlanError(
                "P_SUBJECTS_COUNT", "%s has the wrong number of subjects" % (field,),
                {"expected": expected_count, "actual": len(values)},
            )
        if len(set(values)) != len(values):
            raise PlanError("P_SUBJECTS_DUP", "%s contains duplicates" % (field,))
        outside = sorted(set(values) - set(ALLOWED_SUBJECTS))
        if outside:
            raise PlanError(
                "P_SUBJECTS_OUTSIDE", "%s contains a subject outside the frozen 16" % (field,),
                {"outside": outside},
            )
        return tuple(values)

    train = subject_list(data.get("train_subjects"), "train_subjects", TRAIN_SUBJECT_COUNT)
    val = subject_list(data.get("val_subjects"), "val_subjects", VAL_SUBJECT_COUNT)
    overlap = sorted(set(train) & set(val))
    if overlap:
        raise PlanError(
            "P_SPLIT_OVERLAP", "train and validation subjects overlap", {"overlap": overlap},
        )
    if set(train) | set(val) != set(ALLOWED_SUBJECTS):
        missing = sorted(set(ALLOWED_SUBJECTS) - (set(train) | set(val)))
        raise PlanError(
            "P_SPLIT_COVERAGE", "train+val does not cover exactly the frozen 16",
            {"missing": missing},
        )

    nights_raw = data.get("nights")
    if not isinstance(nights_raw, (list, tuple)):
        raise PlanError("P_NIGHTS", "nights must be a list")
    if len(nights_raw) != N_NIGHTS:
        raise PlanError(
            "P_NIGHTS_COUNT", "nights must contain exactly 32 entries",
            {"expected": N_NIGHTS, "actual": len(nights_raw)},
        )
    specs = []
    seen = set()
    for index, item in enumerate(nights_raw):
        if not isinstance(item, dict):
            raise PlanError("P_NIGHT_OBJECT", "night entry must be an object", {"index": index})
        unknown = sorted(set(item) - _ALLOWED_NIGHT_KEYS)
        if unknown:
            raise PlanError(
                "P_NIGHT_UNKNOWN_KEY", "night entry has keys outside the frozen schema",
                {"index": index, "unknown": unknown, "allowed": sorted(_ALLOWED_NIGHT_KEYS)},
            )
        subject = _normalise_subject(item.get("subject"), "nights[%d].subject" % index)
        night = _normalise_night(item.get("night"))
        if subject not in train and subject not in val:
            raise PlanError(
                "P_NIGHT_SUBJECT", "night subject is outside train/val",
                {"index": index, "subject": subject},
            )
        psg = _safe_name(item.get("psg"), "nights[%d].psg" % index)
        hyp = _safe_name(item.get("hypnogram"), "nights[%d].hypnogram" % index)
        _check_night_filename(psg, subject, night, "psg")
        _check_night_filename(hyp, subject, night, "hypnogram")
        N = _as_int(item.get("N"), "nights[%d].N" % index, "P_N")
        scorable = _as_int(
            item.get("n_scorable"), "nights[%d].n_scorable" % index, "P_SCORABLE"
        )
        if N <= 0:
            raise PlanError("P_N", "N must be positive", {"index": index, "N": N})
        if scorable < 0 or scorable > N:
            raise PlanError(
                "P_SCORABLE", "n_scorable is outside [0, N]",
                {"index": index, "N": N, "n_scorable": scorable},
            )
        source_sha = _hex64(item.get("source_sha256"), "source_sha256", "P_PSG_SHA")
        hyp_sha = _hex64(item.get("hypnogram_sha256"), "hypnogram_sha256", "P_HYP_SHA")
        stages_sha = _hex64(item.get("stages_sha256"), "stages_sha256", "P_STAGES_SHA")
        offset = _as_finite_float(
            item.get("annotation_offset_s"), "annotation_offset_s", "P_OFFSET"
        )
        if abs(offset) > 3600.0:
            raise PlanError(
                "P_OFFSET_RANGE", "annotation offset is implausibly large",
                {"index": index, "offset": offset},
            )
        key = (subject, night)
        if key in seen:
            raise PlanError(
                "P_NIGHT_DUP", "duplicate subject/night in plan", {"subject": subject, "night": night},
            )
        seen.add(key)
        specs.append(
            NightSpec(
                subject=subject,
                night=night,
                psg=psg,
                hypnogram=hyp,
                N=N,
                n_scorable=scorable,
                source_sha256=source_sha,
                hypnogram_sha256=hyp_sha,
                stages_sha256=stages_sha,
                annotation_offset_s=offset,
            )
        )

    for subject in sorted(set(train) | set(val)):
        got = sorted(night.night for night in specs if night.subject == subject)
        if got != ["n1", "n2"]:
            raise PlanError(
                "P_NIGHT_COVERAGE", "each subject must have exactly n1 and n2",
                {"subject": subject, "nights": got},
            )
    return Plan(
        path=os.path.abspath(os.path.expanduser(str(path))),
        sha256=str(sha256),
        cohort=cohort,
        seed=seed,
        train_subjects=train,
        val_subjects=val,
        nights=tuple(specs),
        raw=dict(data),
    )


def load_plan(path, expected_sha256=None):
    if not path:
        raise PlanError("P_MISSING", "--plan is required")
    resolved = os.path.abspath(os.path.expanduser(str(path)))
    if not os.path.isfile(resolved):
        raise PlanError("P_NOT_FOUND", "plan file does not exist", {"path": resolved})
    digest = sha256_file(resolved)
    if expected_sha256:
        if str(expected_sha256).strip().lower() != digest:
            raise PlanError(
                "P_PLAN_SHA", "plan SHA-256 does not match the pinned value",
                {"expected": str(expected_sha256).lower(), "actual": digest},
            )
    with open(resolved, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    plan = validate_plan_dict(data, path=resolved, sha256=digest)
    return plan


def _check_expected_totals(plan, expected_train, expected_val):
    train = sum(item.n_scorable for item in plan.nights_for("train"))
    val = sum(item.n_scorable for item in plan.nights_for("val"))
    if expected_train is not None and int(expected_train) != train:
        raise PlanError(
            "P_TRAIN_TOTAL", "training scorable row count differs from the expected value",
            {"expected": int(expected_train), "actual": train},
        )
    if expected_val is not None and int(expected_val) != val:
        raise PlanError(
            "P_VAL_TOTAL", "validation scorable row count differs from the expected value",
            {"expected": int(expected_val), "actual": val},
        )
    return train, val


# --------------------------------------------------------------------------- #
# Environment, license and official model
# --------------------------------------------------------------------------- #


def _module_version(name):
    try:
        import importlib.metadata as metadata  # Python >= 3.8
        return metadata.version(name)
    except Exception:
        try:
            module = __import__(name)
            return str(getattr(module, "__version__", "unknown"))
        except Exception:
            return "absent"


def check_environment(require_cuda=False, need_mne=True):
    import platform
    import torch

    report = {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_cuda": str(torch.version.cuda),
        "cudnn": (str(torch.backends.cudnn.version())
                  if torch.backends.cudnn.is_available() else "unavailable"),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()),
        "mne": _module_version("mne") if need_mne else _module_version("mne"),
        "pyedflib": _module_version("pyedflib"),
        "pandas": _module_version("pandas"),
        "cpu_count": os.cpu_count(),
    }
    if need_mne:
        try:
            import mne
            report["mne"] = str(mne.__version__)
        except Exception as error:
            raise EnvError(
                "E_MNE", "MNE is required for EDF reading", {"error": repr(error)},
            )
    if report["cuda_available"]:
        devices = []
        for index in range(report["cuda_device_count"]):
            props = torch.cuda.get_device_properties(index)
            devices.append({
                "index": index,
                "name": str(props.name),
                "total_memory_bytes": int(props.total_memory),
                "major": int(props.major),
                "minor": int(props.minor),
            })
        report["cuda_devices"] = devices
    else:
        report["cuda_devices"] = []
    if require_cuda and not report["cuda_available"]:
        raise EnvError(
            "E_CUDA", "--require-cuda was set but CUDA is unavailable",
            {"torch": report["torch"], "cuda_available": False},
        )
    return report


def configure_runtime(seed):
    import torch

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
    except Exception:
        pass
    try:
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass
    try:
        torch.set_float32_matmul_precision("highest")
    except Exception:
        pass
    deterministic = "unavailable"
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        deterministic = "enabled_warn_only"
    except TypeError:
        try:
            torch.use_deterministic_algorithms(True)
            deterministic = "enabled"
        except Exception as error:
            deterministic = "unavailable:%r" % (error,)
    except Exception as error:
        deterministic = "unavailable:%r" % (error,)
    return {
        "seed": seed,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "tf32_allowed": False,
        "deterministic_algorithms": deterministic,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def _load_official_class(args):
    root = os.path.abspath(os.path.expanduser(str(args.attnsleep_root)))
    if not os.path.isdir(root):
        raise ModelError("M_ROOT", "AttnSleep root is not a directory", {"root": root})
    model_path = os.path.join(root, "model", "model.py")
    license_path = os.path.join(root, "LICENSE")
    if not os.path.isfile(model_path):
        raise ModelError("M_MODEL_FILE", "official model/model.py is missing", {"path": model_path})
    if not os.path.isfile(license_path):
        raise ModelError("M_LICENSE_FILE", "official LICENSE is missing", {"path": license_path})
    model_sha = sha256_file(model_path)
    license_sha = sha256_file(license_path)
    expected_model = str(args.expect_model_sha256 or "").strip().lower()
    if expected_model and expected_model not in ("auto", "none"):
        if model_sha != expected_model:
            raise ModelError(
                "M_MODEL_SHA", "official model/model.py SHA-256 differs from the pin",
                {"expected": expected_model, "actual": model_sha, "path": model_path},
            )
    expected_license = str(args.expect_license_sha256 or "").strip().lower()
    if expected_license and expected_license not in ("auto", "none"):
        if license_sha != expected_license:
            raise ModelError(
                "M_LICENSE_SHA", "official LICENSE SHA-256 differs from the pin",
                {"expected": expected_license, "actual": license_sha, "path": license_path},
            )
    with open(license_path, "r", encoding="utf-8", errors="replace") as handle:
        license_text = handle.read()
    mit_ok = ("MIT License" in license_text) and ("Emadeldeen Eldele" in license_text)
    if not mit_ok:
        raise ModelError(
            "M_LICENSE", "official LICENSE is not the expected MIT/Emadeldeen license",
            {"path": license_path, "sha256": license_sha},
        )
    copyright_match = re.search(r"Copyright\s*\(c\)\s*\d{4}\s+([^\n\r]+)", license_text)
    license_info = {
        "path": license_path,
        "sha256": license_sha,
        "spdx": "MIT",
        "mit_ok": True,
        "copyright": copyright_match.group(1).strip() if copyright_match else "Emadeldeen Eldele",
        "expected_sha256": expected_license or None,
        "sha256_match": (not expected_license or expected_license in ("auto", "none")
                         or license_sha == expected_license),
    }

    module_name = "_sit_official_attnsleep_model"
    spec = importlib.util.spec_from_file_location(module_name, model_path)
    if spec is None or spec.loader is None:
        raise ModelError("M_IMPORT", "cannot construct an import spec for model.py",
                         {"path": model_path})
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as error:
        raise ModelError(
            "M_IMPORT", "importing the official model.py failed",
            {"path": model_path, "error": repr(error)},
        )
    cls = getattr(module, "AttnSleep", None)
    if cls is None:
        raise ModelError(
            "M_CLASS", "official model.py does not define class AttnSleep",
            {"path": model_path, "members": [name for name in dir(module) if not name.startswith("_")][:50]},
        )
    try:
        signature = inspect.signature(cls.__init__)
        required = [
            name for name, parameter in signature.parameters.items()
            if name != "self" and parameter.default is inspect.Parameter.empty
            and parameter.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        ]
    except Exception:
        required = []
    if required:
        raise ModelError(
            "M_SIGNATURE", "official AttnSleep() unexpectedly requires arguments",
            {"required": required, "signature": str(signature)},
        )
    model_info = {
        "root": root,
        "model_path": model_path,
        "model_sha256": model_sha,
        "expected_model_sha256": expected_model or None,
        "model_sha256_match": (not expected_model or expected_model in ("auto", "none")
                               or model_sha == expected_model),
        "class": "AttnSleep",
        "class_source": model_path,
        "constructor_required_args": required,
        "module": module_name,
    }
    return cls, model_info, license_info


def _official_unused_parameter_names(model):
    names = []
    for name, _parameter in model.named_parameters():
        if any(pattern.match(name) for pattern in _UNUSED_PARAM_PATTERNS):
            names.append(name)
    return names


def inspect_model(cls):
    import torch
    import torch.nn as nn

    model = cls()
    model.eval()
    fc = getattr(model, "fc", None)
    if not isinstance(fc, nn.Linear):
        raise ModelError("M_FC", "official model has no nn.Linear 'fc' classifier",
                         {"type": type(fc).__name__})
    if int(fc.in_features) != 2400 or int(fc.out_features) != N_CLASSES:
        raise ModelError(
            "M_FC_SHAPE", "official fc is not Linear(2400, 5)",
            {"in_features": int(fc.in_features), "out_features": int(fc.out_features)},
        )
    with torch.no_grad():
        probe = torch.zeros(2, 1, SAMPLES_PER_EPOCH, dtype=torch.float32)
        captured = []
        handle = fc.register_forward_pre_hook(
            lambda _module, inputs: captured.append(tuple(inputs[0].shape))
        )
        try:
            output = model(probe)
        finally:
            handle.remove()
    if tuple(output.shape) != (2, N_CLASSES):
        raise ModelError(
            "M_OUTPUT", "official model output shape is not (B, 5)",
            {"actual": list(output.shape)},
        )
    if not bool(torch.isfinite(output).all()):
        raise ModelError("M_OUTPUT_NAN", "official model produced non-finite probe output")
    if not captured or tuple(captured[0]) != (2, 2400):
        raise ModelError(
            "M_FEATURE", "pre-classifier input is not (B, 2400)",
            {"captured": captured},
        )
    n_params = int(sum(parameter.numel() for parameter in model.parameters()))
    n_trainable = int(sum(parameter.numel() for parameter in model.parameters()
                          if parameter.requires_grad))
    return {
        "class": "AttnSleep",
        "constructor": "AttnSleep()",
        "n_parameters": n_params,
        "n_trainable_parameters": n_trainable,
        "n_state_dict_entries": len(model.state_dict()),
        "input_shape": [None, 1, SAMPLES_PER_EPOCH],
        "input_samples": SAMPLES_PER_EPOCH,
        "input_seconds": EPOCH_SECONDS,
        "input_fs_hz": NATIVE_FS_HZ,
        "input_leads": 1,
        "lead": LEAD,
        "n_classes": N_CLASSES,
        "class_names": list(STAGE_NAMES),
        "classifier": "fc",
        "classifier_shape": [int(fc.in_features), int(fc.out_features)],
        "pre_classifier_feature_dim": int(fc.in_features),
        "pre_classifier_feature_spec": "flattened input to model.fc (2400 = 80 x 30)",
        "unused_by_official_forward": _official_unused_parameter_names(model),
        "unused_by_official_forward_reason": _UNUSED_PARAM_REASON,
        "probe_output_shape": list(output.shape),
        "probe_output_finite": True,
    }


def _weights_init_normal(module):
    import torch.nn as nn

    if type(module) == nn.Conv2d:
        nn.init.normal_(module.weight.data, 0.0, 0.02)
    elif type(module) == nn.Conv1d:
        nn.init.normal_(module.weight.data, 0.0, 0.02)
    elif type(module) == nn.BatchNorm1d:
        nn.init.normal_(module.weight.data, 1.0, 0.02)
        nn.init.constant_(module.bias.data, 0.0)


def calc_class_weight(labels_count):
    """Official Sleep-EDF-20 class-weight formula (model/loss.py consumer).

    ``labels_count`` must be the five training counts in W,N1,N2,N3,REM order.
    """
    counts = [int(value) for value in labels_count]
    if len(counts) != N_CLASSES:
        raise TrainError("T_CLASS_COUNT", "class count vector is not length 5", {"counts": counts})
    if any(value <= 0 for value in counts):
        raise TrainError(
            "T_CLASS_EMPTY", "a training class has zero rows; cannot apply the official weights",
            {"counts": counts},
        )
    total = float(sum(counts))
    factor = 1.0 / float(N_CLASSES)
    mu = [factor * 1.5, factor * 2.0, factor * 1.5, factor, factor * 1.5]
    weights = []
    for index in range(N_CLASSES):
        score = math.log(mu[index] * total / float(counts[index]))
        if score <= 1.0:
            score = 1.0
        weights.append(round(score * mu[index], 2))
    return weights


# --------------------------------------------------------------------------- #
# Label alignment
# --------------------------------------------------------------------------- #


def _stage_code(description):
    text = str(description).strip()
    key = text.lower()
    if key in _STAGE_MAP:
        return _STAGE_MAP[key]
    # Tolerate a leading/trailing whitespace variant and a colon.
    key = key.replace(":", "").strip()
    if key in _STAGE_MAP:
        return _STAGE_MAP[key]
    return None, "unrecognized"


def decode_stage_vector(onsets, durations, descriptions, n_epochs, *, offset_s=0.0,
                        tolerance=_TOLERANCE, strict=True):
    """Decode EDF+ Hypnogram TALs onto the PSG's own 30 s epoch grid.

    The rule mirrors the frozen aligner: exactly one annotation must overlap an
    epoch by more than 1 ms and cover it to within 1 ms.  Ambiguous, partial,
    gap, movement and unknown positions become -1.  No synthetic label is
    invented for an uncovered epoch.
    """
    n_epochs = int(n_epochs)
    if n_epochs <= 0:
        raise DataError("D_N_EPOCHS", "n_epochs must be positive", {"N": n_epochs})
    onsets = np.asarray(onsets, dtype=np.float64).reshape(-1)
    durations = np.asarray(durations, dtype=np.float64).reshape(-1)
    descriptions = [str(item) for item in descriptions]
    if not (len(onsets) == len(durations) == len(descriptions)):
        raise DataError(
            "D_ANN_LENGTH", "annotation arrays have inconsistent lengths",
            {"onsets": len(onsets), "durations": len(durations), "descriptions": len(descriptions)},
        )
    offset = float(offset_s)
    annotations = []
    unrecognized = []
    movement = 0
    unknown = 0
    for onset, duration, description in zip(onsets, durations, descriptions):
        code_kind = _stage_code(description)
        code, kind = code_kind
        if code is None:
            unrecognized.append(description)
            continue
        if not math.isfinite(float(onset)) or not math.isfinite(float(duration)):
            raise DataError(
                "D_ANN_FINITE", "annotation onset/duration is not finite",
                {"description": description, "onset": float(onset), "duration": float(duration)},
            )
        if duration <= 0.0:
            raise DataError(
                "D_ANN_DURATION", "stage annotation has non-positive duration",
                {"description": description, "onset": float(onset), "duration": float(duration)},
            )
        start = float(onset) + offset
        end = start + float(duration)
        annotations.append((start, end, int(code), description))
        if kind == "movement":
            movement += 1
        elif kind == "unknown":
            unknown += 1
    if unrecognized:
        if strict:
            raise DataError(
                "D_ANN_UNRECOGNIZED", "Hypnogram contains unrecognised stage text",
                {"unrecognized": sorted(set(unrecognized))[:20]},
            )
        annotations = annotations  # unknown text is simply ignored
    annotations.sort(key=lambda item: (item[0], item[1], item[2]))
    y = np.full(n_epochs, N_UNUSED, dtype=np.int8)
    counts = Counter({
        "scored": 0, "unknown": 0, "movement": 0, "partial": 0,
        "ambiguous": 0, "gap": 0, "out_of_range": 0,
    })
    active = []
    next_annotation = 0
    first_start = annotations[0][0] if annotations else None
    last_end = max(item[1] for item in annotations) if annotations else None
    n_annotations = len(annotations)
    for index in range(n_epochs):
        start = float(index) * EPOCH_SECONDS
        end = start + EPOCH_SECONDS
        active = [item for item in active if item[1] > start + tolerance]
        while next_annotation < n_annotations and annotations[next_annotation][0] < end:
            active.append(annotations[next_annotation])
            next_annotation += 1
        hits = []
        for annotation in active:
            overlap = min(end, annotation[1]) - max(start, annotation[0])
            if overlap > tolerance:
                hits.append((annotation, overlap))
        if len(hits) == 1:
            annotation, overlap = hits[0]
            code = annotation[2]
            if code < 0:
                if code == -1:
                    # The official mapping treats both '?' and movement as
                    # unusable; distinguish only for the audit counter.
                    pass
                counts["unknown" if "?" in annotation[3] else "movement"] += 1
                continue
            if overlap >= EPOCH_SECONDS - tolerance:
                y[index] = np.int8(code)
                counts["scored"] += 1
            else:
                counts["partial"] += 1
        elif len(hits) > 1:
            counts["ambiguous"] += 1
        else:
            if first_start is None or last_end is None:
                counts["gap"] += 1
            elif end <= first_start + tolerance or start >= last_end - tolerance:
                counts["out_of_range"] += 1
            else:
                counts["gap"] += 1
    return {
        "y": y,
        "n_epochs": n_epochs,
        "n_annotations": len(annotations),
        "movement_annotations": int(movement),
        "unknown_annotations": int(unknown),
        "unrecognized_annotations": sorted(set(unrecognized)),
        "counts": dict(counts),
        "n_scorable": int(counts["scored"]),
        "stage_counts": {name: int((y == index).sum()) for index, name in enumerate(STAGE_NAMES)},
        "n_unused": int((y == N_UNUSED).sum()),
        "offset_s": offset,
        "tolerance_s": tolerance,
    }


def _decode_from_mne_annotations(annotations, n_epochs, offset_s):
    onsets = np.asarray(annotations.onset, dtype=np.float64)
    durations = np.asarray(annotations.duration, dtype=np.float64)
    descriptions = [str(item) for item in annotations.description]
    return decode_stage_vector(
        onsets, durations, descriptions, n_epochs, offset_s=offset_s,
        tolerance=_TOLERANCE, strict=True,
    )


# --------------------------------------------------------------------------- #
# Data verification and loading
# --------------------------------------------------------------------------- #


def _mne_raw(path, preload):
    import mne
    return mne.io.read_raw_edf(path, include=[LEAD], stim_channel=None,
                               preload=bool(preload), verbose=False)


def native_epochs(raw, n_epochs):
    samples = raw.get_data(picks=[LEAD], stop=n_epochs * SAMPLES_PER_EPOCH)
    if samples.shape != (1, n_epochs * SAMPLES_PER_EPOCH):
        raise DataError("D_SIGNAL_SHAPE", "native EEG length differs from the epoch grid",
                        {"shape": list(samples.shape), "N": n_epochs})
    epochs = (samples[0] * 1e6).astype(np.float32).reshape(n_epochs, SAMPLES_PER_EPOCH)
    if not np.isfinite(epochs).all():
        raise DataError("D_SIGNAL_NONFINITE", "PSG epoch block contains non-finite values")
    return epochs


def verify_and_load_night(spec, sc_root, *, load_signal, logger=None):
    import mne

    started = time.perf_counter()
    psg_path = _resolve_under(sc_root, spec.psg)
    hyp_path = _resolve_under(sc_root, spec.hypnogram)
    psg_sha = sha256_file(psg_path)
    if psg_sha != spec.source_sha256:
        raise DataError(
            "D_PSG_SHA", "PSG SHA-256 differs from the plan",
            {"subject": spec.subject, "night": spec.night, "path": psg_path,
             "expected": spec.source_sha256, "actual": psg_sha},
        )
    hyp_sha = sha256_file(hyp_path)
    if hyp_sha != spec.hypnogram_sha256:
        raise DataError(
            "D_HYP_SHA", "Hypnogram SHA-256 differs from the plan",
            {"subject": spec.subject, "night": spec.night, "path": hyp_path,
             "expected": spec.hypnogram_sha256, "actual": hyp_sha},
        )
    raw = None
    try:
        raw = _mne_raw(psg_path, preload=load_signal)
        channel_names = [str(name).strip() for name in raw.ch_names]
        matches = [index for index, name in enumerate(channel_names) if name == LEAD]
        if len(matches) != 1:
            raise DataError(
                "D_CHANNEL", "the exact lead is not present exactly once",
                {"lead": LEAD, "matches": matches, "channels": channel_names},
            )
        fs = float(raw.info["sfreq"])
        if abs(fs - NATIVE_FS_HZ) > 1e-9:
            raise DataError(
                "D_FS", "PSG native sampling rate is not 100 Hz",
                {"subject": spec.subject, "night": spec.night, "actual_fs": fs},
            )
        n_times = int(raw.n_times)
        n_epochs_floor = n_times // SAMPLES_PER_EPOCH
        tail_samples = n_times - n_epochs_floor * SAMPLES_PER_EPOCH
        if n_epochs_floor != spec.N:
            raise DataError(
                "D_N", "PSG complete-30s-epoch count differs from the plan",
                {"subject": spec.subject, "night": spec.night,
                 "expected_N": spec.N, "actual_N": n_epochs_floor,
                 "n_times": n_times, "fs": fs, "tail_samples": tail_samples},
            )
        ann = mne.read_annotations(hyp_path)
        if ann is None:
            raise DataError(
                "D_ANNOTATIONS", "MNE returned no Hypnogram annotations",
                {"path": hyp_path},
            )
        decoded = _decode_from_mne_annotations(ann, spec.N, spec.annotation_offset_s)
        y = decoded["y"]
        if decoded["n_scorable"] != spec.n_scorable:
            raise DataError(
                "D_SCORABLE", "decoded scorable epoch count differs from the plan",
                {"subject": spec.subject, "night": spec.night,
                 "expected": spec.n_scorable, "actual": decoded["n_scorable"],
                 "counts": decoded["counts"], "stage_counts": decoded["stage_counts"]},
            )
        actual_stage_sha = sha256_array_int8(y)
        stage_sha_encoding = "int8"
        if actual_stage_sha != spec.stages_sha256:
            uint8_sha = hashlib.sha256(
                np.ascontiguousarray(y.view(np.uint8)).tobytes()
            ).hexdigest()
            if uint8_sha == spec.stages_sha256:
                stage_sha_encoding = "uint8-compat"
            else:
                raise DataError(
                    "D_STAGES_SHA", "decoded stage-vector SHA-256 differs from the plan",
                    {"subject": spec.subject, "night": spec.night,
                     "expected": spec.stages_sha256, "actual": actual_stage_sha,
                     "uint8_sha256": uint8_sha, "n_scorable": decoded["n_scorable"],
                     "counts": decoded["counts"], "stage_counts": decoded["stage_counts"]},
                )
        block = native_epochs(raw, spec.N) if load_signal else None
        report = {
            "subject": spec.subject,
            "night": spec.night,
            "psg": spec.psg,
            "hypnogram": spec.hypnogram,
            "psg_path": psg_path,
            "hypnogram_path": hyp_path,
            "source_sha256": psg_sha,
            "hypnogram_sha256": hyp_sha,
            "source_sha256_match": True,
            "hypnogram_sha256_match": True,
            "N": spec.N,
            "n_scorable": decoded["n_scorable"],
            "n_unused": decoded["n_unused"],
            "stage_counts": decoded["stage_counts"],
            "annotation_count": decoded["n_annotations"],
            "annotation_offset_s": spec.annotation_offset_s,
            "annotation_counts": decoded["counts"],
            "movement_annotations": decoded["movement_annotations"],
            "unknown_annotations": decoded["unknown_annotations"],
            "native_fs_hz": fs,
            "samples_per_epoch": SAMPLES_PER_EPOCH,
            "n_times": n_times,
            "tail_samples": int(tail_samples),
            "lead": LEAD,
            "signal_units": "uV",
            "stage_sha256": actual_stage_sha,
            "stages_sha256_expected": spec.stages_sha256,
            "stages_sha256_match": True,
            "stage_sha_encoding": stage_sha_encoding,
            "decode_seconds": round(time.perf_counter() - started, 3),
        }
        return report, y, block
    finally:
        if raw is not None:
            try:
                raw.close()
            except Exception:
                pass


def prepare_dataset(plan, sc_root, *, load_signals, logger):
    started = time.perf_counter()
    train_nights = plan.nights_for("train")
    val_nights = plan.nights_for("val")
    train_total = sum(item.n_scorable for item in train_nights)
    val_total = sum(item.n_scorable for item in val_nights)
    train_X = np.empty((train_total, SAMPLES_PER_EPOCH), dtype=np.float32) if load_signals else None
    train_y = np.empty(train_total, dtype=np.int8) if load_signals else None
    val_X = np.empty((val_total, SAMPLES_PER_EPOCH), dtype=np.float32) if load_signals else None
    val_y = np.empty(val_total, dtype=np.int8) if load_signals else None
    offsets = {"train": 0, "val": 0}
    reports = []
    totals = {
        "train": {"n_nights": 0, "n_epochs": 0, "n_scorable": 0,
                  "stage_counts": {name: 0 for name in STAGE_NAMES}},
        "val": {"n_nights": 0, "n_epochs": 0, "n_scorable": 0,
                "stage_counts": {name: 0 for name in STAGE_NAMES}},
    }
    for spec in plan.nights:
        split = plan.split_of(spec.subject)
        if logger:
            logger.info(
                "[data] %s/%s %s (%s) N=%d scorable=%d",
                spec.subject, spec.night, spec.psg, split, spec.N, spec.n_scorable,
            )
        report, y, block = verify_and_load_night(
            spec, sc_root, load_signal=bool(load_signals), logger=logger
        )
        report["split"] = split
        reports.append(report)
        if load_signals:
            target_X = train_X if split == "train" else val_X
            target_y = train_y if split == "train" else val_y
            mask = y >= 0
            count = int(mask.sum())
            if count != spec.n_scorable:
                raise DataError(
                    "D_ROW_COUNT", "scorable mask count differs from the plan",
                    {"subject": spec.subject, "night": spec.night,
                     "expected": spec.n_scorable, "actual": count},
                )
            start = offsets[split]
            stop = start + count
            if stop > target_X.shape[0]:
                raise DataError("D_ALLOC", "preallocated split array is too small",
                                {"split": split, "stop": stop, "size": target_X.shape[0]})
            target_X[start:stop] = block[mask]
            target_y[start:stop] = y[mask]
            offsets[split] = stop
        totals[split]["n_nights"] += 1
        totals[split]["n_epochs"] += int(spec.N)
        totals[split]["n_scorable"] += int(spec.n_scorable)
        for index, name in enumerate(STAGE_NAMES):
            totals[split]["stage_counts"][name] += int((y == index).sum())
        if logger:
            logger.info(
                "[data]   %s/%s OK N=%d scorable=%d W=%d N1=%d N2=%d N3=%d REM=%d %.2fs",
                spec.subject, spec.night, spec.N, report["n_scorable"],
                report["stage_counts"]["W"], report["stage_counts"]["N1"],
                report["stage_counts"]["N2"], report["stage_counts"]["N3"],
                report["stage_counts"]["REM"], report["decode_seconds"],
            )
    elapsed = time.perf_counter() - started
    if load_signals:
        for split in ("train", "val"):
            expected = train_total if split == "train" else val_total
            if offsets[split] != expected:
                raise DataError(
                    "D_FILL", "filled rows do not equal the plan's scorable rows",
                    {"split": split, "expected": expected, "actual": offsets[split]},
                )
    for split in ("train", "val"):
        totals[split]["n_epochs_total"] = totals[split]["n_epochs"]
        totals[split]["n_unscorable"] = totals[split]["n_epochs"] - totals[split]["n_scorable"]
    return {
        "train_X": train_X,
        "train_y": train_y,
        "val_X": val_X,
        "val_y": val_y,
        "train_total": train_total,
        "val_total": val_total,
        "nights": reports,
        "totals": totals,
        "elapsed_s": round(elapsed, 3),
        "signal_units": "uV (MNE EEG data-frame scaling; official AttnSleep path)",
        "no_resampling": True,
        "no_filter": True,
        "no_normalisation": True,
        "no_edge_trimming": True,
    }


# --------------------------------------------------------------------------- #
# Metrics and training
# --------------------------------------------------------------------------- #


def _confusion(y_true, y_pred, n_classes=N_CLASSES):
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise TrainError("T_METRIC_SHAPE", "metric arrays have different lengths")
    matrix = np.bincount(
        y_true * n_classes + y_pred, minlength=n_classes * n_classes
    ).reshape(n_classes, n_classes)
    return matrix.astype(np.int64)


def _classification_metrics(matrix):
    matrix = np.asarray(matrix, dtype=np.int64)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    true_positive = np.diag(matrix)
    precision = np.divide(
        true_positive, predicted, out=np.zeros(N_CLASSES, dtype=np.float64),
        where=predicted > 0,
    )
    recall = np.divide(
        true_positive, support, out=np.zeros(N_CLASSES, dtype=np.float64),
        where=support > 0,
    )
    f1 = np.divide(
        2.0 * precision * recall, precision + recall,
        out=np.zeros(N_CLASSES, dtype=np.float64), where=(precision + recall) > 0,
    )
    total = int(matrix.sum())
    accuracy = float(true_positive.sum() / total) if total else 0.0
    per_class = {}
    for index, name in enumerate(STAGE_NAMES):
        per_class[name] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
            "predicted": int(predicted[index]),
        }
    return {
        "n": total,
        "accuracy": accuracy,
        "macro_f1": float(np.mean(f1)),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }


def _evaluate(model, loader, criterion, device):
    import torch
    import torch.nn.functional as F

    model.eval()
    loss_weighted = 0.0
    weight_total = 0.0
    loss_unweighted = 0.0
    total = 0
    predictions = []
    targets = []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            logits = model(batch_x)
            loss_weighted += float(F.cross_entropy(
                logits, batch_y, weight=criterion.weight, reduction="sum").item())
            weight_total += float(criterion.weight[batch_y].sum().item())
            loss_unweighted += float(F.cross_entropy(logits, batch_y, reduction="sum").item())
            predictions.append(logits.argmax(dim=1).detach().cpu().numpy())
            targets.append(batch_y.detach().cpu().numpy())
            total += int(batch_y.shape[0])
    matrix = _confusion(np.concatenate(targets), np.concatenate(predictions))
    metrics = _classification_metrics(matrix)
    metrics["loss"] = loss_weighted / weight_total
    metrics["loss_unweighted"] = loss_unweighted / total
    return metrics


def _state_dict_cpu(model):
    import torch
    return OrderedDict(
        (name, tensor.detach().to("cpu").clone())
        for name, tensor in model.state_dict().items()
    )


def _save_state_dict_atomic(state_dict, path):
    import torch
    tmp = path + ".tmp"
    torch.save(state_dict, tmp)
    os.replace(tmp, path)


def _load_state_dict(path):
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _state_dict_digest(state_dict):
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(np.ascontiguousarray(tensor.numpy()).tobytes())
    return digest.hexdigest()


def _training_recipe(args):
    items = [
        {
            "item": "model",
            "official": "AttnSleep() from model/model.py; no constructor args",
            "implemented": "official class imported via --attnsleep-root",
            "deviation": None,
        },
        {
            "item": "input",
            "official": "single lead Fpz-Cz, 30 s, 100 Hz, (B,1,3000); EEG in microvolts",
            "implemented": "native 100 Hz PSG, exact lead, 3000 samples/30 s epoch, no resampling/filter/normalisation",
            "deviation": "none (no 200 Hz cache; in-place common 30 s grid)",
        },
        {
            "item": "initialisation",
            "official": "weights_init_normal: Conv1d N(0,0.02); BatchNorm1d N(1,0.02), bias 0",
            "implemented": "same function applied to the official model",
            "deviation": None,
        },
        {
            "item": "optimizer",
            "official": "Adam(lr=1e-3, weight_decay=1e-3, amsgrad=True)",
            "implemented": "Adam(lr=%.6g, weight_decay=%.6g, amsgrad=%s)"
                           % (args.lr, args.weight_decay, args.amsgrad),
            "deviation": None,
        },
        {
            "item": "loss",
            "official": "weighted CrossEntropyLoss with Sleep-EDF-20 mu=[0.3,0.4,0.3,0.2,0.3] formula",
            "implemented": "same formula; class counts from training split only",
            "deviation": "official loader pooled train+test class counts; here validation labels do not influence weights",
        },
        {
            "item": "batch_size",
            "official": "128",
            "implemented": str(int(args.batch_size)),
            "deviation": None if int(args.batch_size) == 128 else "non-official batch size",
        },
        {
            "item": "epochs",
            "official": "100",
            "implemented": str(int(args.epochs)),
            "deviation": None if int(args.epochs) == 100 else "non-official epoch count",
        },
        {
            "item": "lr_schedule",
            "official": "1e-3, drop to 1e-4 after epoch 10",
            "implemented": "drop to %.6g after epoch %d" % (args.lr_after_drop, args.lr_drop_epoch),
            "deviation": None if (float(args.lr_after_drop) == 1e-4 and int(args.lr_drop_epoch) == 10)
                         else "non-official schedule",
        },
        {
            "item": "model_selection",
            "official": "max validation accuracy; validation fold was the evaluation fold",
            "implemented": "subject-disjoint validation; select min %s" % (args.select_metric,),
            "deviation": "deliberate correction for leakage; select-metric configurable",
        },
        {
            "item": "sleep_period_trim",
            "official": "trim 60 all-Wake epochs around first/last sleep epoch",
            "implemented": "all scorable epochs on the plan's grid",
            "deviation": "plan's n_scorable is the full scored grid; no edge trimming",
        },
        {
            "item": "subject_split",
            "official": "20-fold cross-validation over subjects",
            "implemented": "12 train / 4 validation subjects fixed by the plan; 29 other SC subjects untouched",
            "deviation": "fixed subject-disjoint split for a held-out application reference",
        },
        {
            "item": "labels",
            "official": "W=0,N1=1,N2=2,N3=3 (3/4 merged),REM=4; ?/movement dropped",
            "implemented": "same mapping; -1 marks unused epochs",
            "deviation": None,
        },
        {
            "item": "seed",
            "official": "123",
            "implemented": str(int(args.seed)),
            "deviation": "protocol seed 20261120 replaces the official seed",
        },
        {
            "item": "determinism",
            "official": "torch.manual_seed(123), CuDNN deterministic=False, benchmark=False",
            "implemented": "full seed + CuDNN deterministic=True, benchmark=False, TF32 off, torch deterministic warn_only",
            "deviation": "stricter determinism than the official trainer",
        },
        {
            "item": "checkpoint",
            "official": "trainer saved predictions/checkpoint objects",
            "implemented": "pure best state_dict + JSON parameter record; no optimiser state",
            "deviation": "checkpoint format only",
        },
        {
            "item": "unused_official_parameters",
            "official": "MultiHeadedAttention.convs[0] and the first SublayerOutput LayerNorm affine parameters are outside the published forward graph",
            "implemented": "kept unchanged in the architecture and state_dict; recorded explicitly, not trained by design",
            "deviation": None,
        },
    ]
    return {
        "official_source": "AttnSleep (TNSRE 2021), MIT, model/model.py",
        "items": items,
        "effective": {
            "optimizer": "Adam",
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "amsgrad": bool(args.amsgrad),
            "batch_size": int(args.batch_size),
            "eval_batch_size": int(args.eval_batch_size),
            "epochs": int(args.epochs),
            "lr_drop_epoch": int(args.lr_drop_epoch),
            "lr_after_drop": float(args.lr_after_drop),
            "select_metric": str(args.select_metric),
            "seed": int(args.seed),
            "num_workers": int(args.num_workers),
            "amp": False,
            "class_weight_source": "training split only",
        },
    }


def _out_dir(path, label):
    if not path:
        raise TrainError("T_OUT", "--out is required for %s" % (label,))
    out = os.path.abspath(os.path.expanduser(str(path)))
    if os.path.exists(out):
        if not os.path.isdir(out):
            raise TrainError("T_OUT_FILE", "output path exists and is not a directory", {"out": out})
        if os.listdir(out):
            raise TrainError(
                "T_OUT_NONEMPTY", "output directory is not empty; use a fresh root",
                {"out": out},
            )
    else:
        os.makedirs(out, exist_ok=True)
    return out


def _setup_logging(logfile=None):
    logger = logging.getLogger("sit_attnsleep")
    logger.setLevel(logging.INFO)
    logger.handlers[:] = []
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)
    if logfile:
        file_handler = logging.FileHandler(logfile, mode="a", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def _device_from_arg(args):
    import torch
    requested = str(args.device or "auto").strip().lower()
    if requested in ("", "auto"):
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda"):
        if not torch.cuda.is_available():
            raise EnvError("E_DEVICE", "CUDA device requested but CUDA is unavailable",
                           {"device": args.device})
        if ":" in requested:
            index = int(requested.split(":", 1)[1])
            if index >= torch.cuda.device_count():
                raise EnvError("E_DEVICE_INDEX", "CUDA device index is unavailable",
                               {"device": requested, "count": torch.cuda.device_count()})
        return torch.device(requested)
    if requested == "cpu":
        return torch.device("cpu")
    raise EnvError("E_DEVICE", "device must be auto, cpu or cuda[:index]", {"device": args.device})


def _gpu_snapshot(device):
    import torch
    if device.type != "cuda":
        return {"device": "cpu"}
    index = device.index if device.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    return {
        "device": str(device),
        "name": str(props.name),
        "total_memory_bytes": int(props.total_memory),
        "capability": [int(props.major), int(props.minor)],
        "allocated_bytes": int(torch.cuda.memory_allocated(index)),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(index)),
    }


def _run_train(args, logger):
    started_at = _utc_now()
    started = time.perf_counter()
    env = check_environment(require_cuda=bool(args.require_cuda), need_mne=True)
    cls, model_source, license_info = _load_official_class(args)
    model_info = inspect_model(cls)
    plan = load_plan(args.plan, args.expect_plan_sha256)
    train_rows, val_rows = _check_expected_totals(
        plan, args.expect_train_scorable, args.expect_val_scorable
    )
    if int(args.seed) != plan.seed or int(args.seed) != SEED:
        raise PlanError(
            "P_CLI_SEED", "CLI seed must equal the plan and protocol seed",
            {"cli": int(args.seed), "plan": plan.seed, "protocol": SEED},
        )
    if int(args.epochs) <= 0:
        raise TrainError("T_EPOCHS", "--epochs must be positive")
    out = _out_dir(args.out, "--train")
    logger = _setup_logging(os.path.join(out, "train.log"))
    runtime = configure_runtime(args.seed)
    device = _device_from_arg(args)
    if device.type == "cuda" and not env["cuda_available"]:
        raise EnvError("E_CUDA", "CUDA device selected but unavailable")
    logger.info("[run] out=%s", out)
    logger.info("[run] plan=%s sha256=%s", plan.path, plan.sha256)
    logger.info("[run] seed=%d device=%s", args.seed, device)
    logger.info("[model] %s sha256=%s params=%d", model_source["class"],
                model_source["model_sha256"], model_info["n_parameters"])
    logger.info("[license] %s sha256=%s MIT=%s", license_info["path"],
                license_info["sha256"], license_info["mit_ok"])
    logger.info("[split] train=%s", ",".join(plan.train_subjects))
    logger.info("[split] val=%s", ",".join(plan.val_subjects))

    _atomic_write_json(os.path.join(out, "run_status.json"), {
        "status": "RUNNING",
        "started_at": started_at,
        "plan_sha256": plan.sha256,
        "seed": int(args.seed),
        "device": str(device),
    })

    try:
        data = prepare_dataset(plan, args.sc_root, load_signals=True, logger=logger)
        train_counts = [data["totals"]["train"]["stage_counts"][name] for name in STAGE_NAMES]
        val_counts = [data["totals"]["val"]["stage_counts"][name] for name in STAGE_NAMES]
        if any(value <= 0 for value in train_counts):
            raise TrainError("T_CLASS_EMPTY", "training split lacks a class", {"counts": train_counts})
        if any(value <= 0 for value in val_counts):
            raise TrainError("T_VAL_CLASS_EMPTY", "validation split lacks a class",
                             {"counts": val_counts})
        class_weights = calc_class_weight(train_counts)
        logger.info("[loss] train class counts=%s", train_counts)
        logger.info("[loss] official-formula class weights=%s", class_weights)
        logger.info("[data] train rows=%d val rows=%d (%.1fs)", data["train_total"],
                    data["val_total"], data["elapsed_s"])
        recipe = _training_recipe(args)
        run_config = {
            "schema": RUN_SCHEMA,
            "status": "RUNNING",
            "started_at": started_at,
            "plan": plan.summary(),
            "environment": env,
            "runtime": runtime,
            "model": dict(model_info, **{
                "model_path": model_source["model_path"],
                "model_sha256": model_source["model_sha256"],
                "model_sha256_match": model_source["model_sha256_match"],
            }),
            "license": license_info,
            "input_contract": {
                "lead": LEAD,
                "fs_hz": NATIVE_FS_HZ,
                "epoch_seconds": EPOCH_SECONDS,
                "samples_per_epoch": SAMPLES_PER_EPOCH,
                "input_shape": [None, 1, SAMPLES_PER_EPOCH],
                "units": "uV (MNE EEG data-frame scaling; official AttnSleep path)",
                "resampling": "none; native 100 Hz",
                "filtering": "none",
                "normalisation": "none",
                "epoch_alignment": "PSG [i*30,(i+1)*30), in place with the 200 Hz SIT-JEPA cache",
            },
            "recipe": recipe,
            "class_weight_counts": dict(zip(STAGE_NAMES, train_counts)),
            "class_weights": dict(zip(STAGE_NAMES, class_weights)),
            "split": {
                "train_subjects": list(plan.train_subjects),
                "val_subjects": list(plan.val_subjects),
                "union_subjects": sorted(set(plan.train_subjects) | set(plan.val_subjects),
                                         key=lambda item: int(item)),
                "n_subjects": len(set(plan.train_subjects) | set(plan.val_subjects)),
                "excluded_policy": "the other 29 Sleep-EDF SC subjects are never opened",
            },
            "data": {
                "train": data["totals"]["train"],
                "val": data["totals"]["val"],
                "nights": data["nights"],
                "elapsed_s": data["elapsed_s"],
                "signal_units": data["signal_units"],
                "no_resampling": True,
                "no_filter": True,
                "no_normalisation": True,
                "no_edge_trimming": True,
            },
            "training": {
                "class_weights": class_weights,
                "class_weight_counts": dict(zip(STAGE_NAMES, train_counts)),
                "batch_size": int(args.batch_size),
                "eval_batch_size": int(args.eval_batch_size),
                "epochs_planned": int(args.epochs),
                "lr": float(args.lr),
                "lr_after_drop": float(args.lr_after_drop),
                "lr_drop_epoch": int(args.lr_drop_epoch),
                "weight_decay": float(args.weight_decay),
                "amsgrad": bool(args.amsgrad),
                "select_metric": str(args.select_metric),
                "selection_direction": "min" if args.select_metric == "val_loss" else "max",
            },
        }
        _atomic_write_json(os.path.join(out, "run_config.json"), run_config)

        model = cls()
        model.apply(_weights_init_normal)
        model.to(device)
        import torch
        import torch.nn as nn
        if device.type == "cuda":
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(device)

        train_x_tensor = torch.from_numpy(data["train_X"][:, None, :])
        train_y_tensor = torch.from_numpy(data["train_y"].astype(np.int64))
        val_x_tensor = torch.from_numpy(data["val_X"][:, None, :])
        val_y_tensor = torch.from_numpy(data["val_y"].astype(np.int64))
        train_dataset = torch.utils.data.TensorDataset(train_x_tensor, train_y_tensor)
        val_dataset = torch.utils.data.TensorDataset(val_x_tensor, val_y_tensor)
        generator = torch.Generator()
        generator.manual_seed(int(args.seed))

        def _worker_init(worker_id):
            seed = int(args.seed) + int(worker_id)
            np.random.seed(seed)
            random.seed(seed)

        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=int(args.batch_size), shuffle=True,
            num_workers=int(args.num_workers), pin_memory=(device.type == "cuda"),
            drop_last=False, generator=generator,
            worker_init_fn=_worker_init if int(args.num_workers) > 0 else None,
            persistent_workers=bool(int(args.num_workers) > 0),
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=int(args.eval_batch_size), shuffle=False,
            num_workers=int(args.num_workers), pin_memory=(device.type == "cuda"),
            drop_last=False,
        )
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
        )
        optimizer = torch.optim.Adam(
            model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay),
            amsgrad=bool(args.amsgrad),
        )
        best_metric = float("inf") if args.select_metric == "val_loss" else float("-inf")
        best_epoch = None
        best_metrics = None
        best_state = None
        history = []
        global_step = 0
        checkpoint_path = os.path.join(out, "best_state_dict.pt")
        best_metrics_path = os.path.join(out, "best_metrics.json")
        log_path = os.path.join(out, "train_log.jsonl")
        with open(log_path, "w", encoding="utf-8") as history_handle:
            for epoch in range(1, int(args.epochs) + 1):
                epoch_started = time.perf_counter()
                if epoch == int(args.lr_drop_epoch) + 1:
                    for group in optimizer.param_groups:
                        group["lr"] = float(args.lr_after_drop)
                    logger.info("[train] epoch %d lr -> %.6g", epoch, args.lr_after_drop)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                model.train()
                train_loss = 0.0
                train_loss_unweighted = 0.0
                train_correct = 0
                train_total = 0
                for batch_x, batch_y in train_loader:
                    batch_x = batch_x.to(device, non_blocking=True)
                    batch_y = batch_y.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(batch_x)
                    loss = criterion(logits, batch_y)
                    loss.backward()
                    optimizer.step()
                    count = int(batch_y.shape[0])
                    train_loss += float(loss.item()) * count
                    train_loss_unweighted += float(
                        nn.functional.cross_entropy(logits, batch_y).item()
                    ) * count
                    train_correct += int((logits.argmax(dim=1) == batch_y).sum().item())
                    train_total += count
                    global_step += 1
                train_metrics = {
                    "n": train_total,
                    "loss": train_loss / float(train_total),
                    "loss_unweighted": train_loss_unweighted / float(train_total),
                    "accuracy": train_correct / float(train_total),
                }
                val_metrics = _evaluate(model, val_loader, criterion, device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                epoch_seconds = time.perf_counter() - epoch_started
                lr = float(optimizer.param_groups[0]["lr"])
                record = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "lr": lr,
                    "train": train_metrics,
                    "val": val_metrics,
                    "epoch_seconds": round(epoch_seconds, 3),
                    "timestamp": _utc_now(),
                }
                history.append(record)
                history_handle.write(json.dumps(record, sort_keys=True, default=_json_default) + "\n")
                history_handle.flush()
                logger.info(
                    "[epoch %03d] lr=%.6g train_loss=%.4f train_acc=%.4f "
                    "val_loss=%.4f val_acc=%.4f val_macro_f1=%.4f %.1fs",
                    epoch, lr, train_metrics["loss"], train_metrics["accuracy"],
                    val_metrics["loss"], val_metrics["accuracy"], val_metrics["macro_f1"],
                    epoch_seconds,
                )
                selected_value = float(val_metrics[args.select_metric.removeprefix("val_")])
                if not math.isfinite(selected_value):
                    raise TrainError("T_NONFINITE_VAL", "validation metric is non-finite",
                                     {"epoch": epoch, "metric": args.select_metric})
                better = (selected_value < best_metric - 1e-12
                          if args.select_metric == "val_loss"
                          else selected_value > best_metric + 1e-12)
                if best_epoch is None or better:
                    best_metric = selected_value
                    best_epoch = epoch
                    best_metrics = dict(val_metrics)
                    best_metrics.update({
                        "epoch": epoch,
                        "global_step": global_step,
                        "lr": lr,
                        "selection_metric": args.select_metric,
                        "selection_value": selected_value,
                        "selected_at": _utc_now(),
                    })
                    best_state = _state_dict_cpu(model)
                    _save_state_dict_atomic(best_state, checkpoint_path)
                    _atomic_write_json(best_metrics_path, best_metrics)
                    logger.info("[select] new best epoch=%d %s=%.6f", epoch,
                                args.select_metric, selected_value)

        if best_epoch is None or best_state is None:
            raise TrainError("T_NO_BEST", "training produced no selected checkpoint")

        # Verify the pure state_dict is loadable and bit-identical.
        loaded = _load_state_dict(checkpoint_path)
        if list(loaded.keys()) != list(best_state.keys()):
            raise TrainError("T_CKPT_KEYS", "reloaded checkpoint key set differs")
        for name in best_state:
            if not bool(torch.equal(loaded[name], best_state[name])):
                raise TrainError("T_CKPT_TENSOR", "reloaded checkpoint tensor differs",
                                 {"key": name})
        del loaded
        checkpoint_sha = sha256_file(checkpoint_path)
        state_dict_sha = _state_dict_digest(best_state)
        checkpoint_info = {
            "path": checkpoint_path,
            "sha256": checkpoint_sha,
            "state_dict_sha256": state_dict_sha,
            "n_tensors": len(best_state),
            "n_parameters": int(sum(tensor.numel() for tensor in best_state.values())),
            "format": "pure state_dict (OrderedDict[str, Tensor]); no optimiser, no metadata",
            "load_verified": True,
            "best_epoch": int(best_epoch),
            "selection_metric": str(args.select_metric),
            "selection_value": float(best_metric),
        }
        best_params = {
            "schema": RUN_SCHEMA,
            "best_epoch": int(best_epoch),
            "global_step": int(best_metrics["global_step"]),
            "model": dict(model_info, **{
                "model_path": model_source["model_path"],
                "model_sha256": model_source["model_sha256"],
            }),
            "license": license_info,
            "training": run_config["training"],
            "selection": {
                "metric": str(args.select_metric),
                "direction": "min" if args.select_metric == "val_loss" else "max",
                "value": float(best_metric),
            },
            "seed": int(args.seed),
            "plan_sha256": plan.sha256,
            "data": {
                "train_subjects": list(plan.train_subjects),
                "val_subjects": list(plan.val_subjects),
                "train_rows": int(data["train_total"]),
                "val_rows": int(data["val_total"]),
                "train_stage_counts": data["totals"]["train"]["stage_counts"],
                "val_stage_counts": data["totals"]["val"]["stage_counts"],
            },
            "checkpoint": checkpoint_info,
        }
        _atomic_write_json(os.path.join(out, "best_params.json"), best_params)
        _atomic_write_json(os.path.join(out, "label_ledger.json"), {
            "schema": "sit-jbhi-attnsleep-sc-label-ledger-v1",
            "plan_sha256": plan.sha256,
            "stage_names": list(STAGE_NAMES),
            "train": data["totals"]["train"],
            "val": data["totals"]["val"],
            "nights": data["nights"],
        })
        _atomic_write_json(os.path.join(out, "training_recipe.json"), recipe)

        elapsed = time.perf_counter() - started
        manifest = {
            "schema": RUN_SCHEMA,
            "status": "COMPLETED",
            "mode": "train",
            "started_at": started_at,
            "finished_at": _utc_now(),
            "elapsed_s": round(elapsed, 3),
            "plan": plan.summary(),
            "environment": env,
            "runtime": runtime,
            "license": license_info,
            "model": dict(model_info, **{
                "model_path": model_source["model_path"],
                "model_sha256": model_source["model_sha256"],
                "model_sha256_match": model_source["model_sha256_match"],
            }),
            "input_contract": run_config["input_contract"],
            "recipe": recipe,
            "split": run_config["split"],
            "data": run_config["data"],
            "training": {
                "class_weights": class_weights,
                "class_weight_counts": dict(zip(STAGE_NAMES, train_counts)),
                "batch_size": int(args.batch_size),
                "eval_batch_size": int(args.eval_batch_size),
                "epochs_planned": int(args.epochs),
                "epochs_completed": len(history),
                "lr": float(args.lr),
                "lr_after_drop": float(args.lr_after_drop),
                "lr_drop_epoch": int(args.lr_drop_epoch),
                "weight_decay": float(args.weight_decay),
                "amsgrad": bool(args.amsgrad),
                "global_step": int(global_step),
                "best_epoch": int(best_epoch),
                "best_metrics": best_metrics,
                "final_lr": float(optimizer.param_groups[0]["lr"]),
                "train_log": "train_log.jsonl",
                "epoch_count_in_log": len(history),
            },
            "gpu": _gpu_snapshot(device),
            "outputs": {
                "best_state_dict": checkpoint_info,
                "best_metrics": "best_metrics.json",
                "best_params": "best_params.json",
                "run_config": "run_config.json",
                "label_ledger": "label_ledger.json",
                "training_recipe": "training_recipe.json",
                "train_log": "train_log.jsonl",
            },
        }
        _atomic_write_json(os.path.join(out, "run_manifest.json"), manifest)
        _atomic_write_json(os.path.join(out, "run_status.json"), {
            "status": "COMPLETED",
            "started_at": started_at,
            "finished_at": manifest["finished_at"],
            "elapsed_s": manifest["elapsed_s"],
            "plan_sha256": plan.sha256,
            "seed": int(args.seed),
            "device": str(device),
            "best_epoch": int(best_epoch),
            "checkpoint_sha256": checkpoint_sha,
        })
        logger.info("[done] best epoch=%d %s=%.6f checkpoint=%s sha256=%s",
                    best_epoch, args.select_metric, best_metric, checkpoint_path,
                    checkpoint_sha)
        logger.info("[done] manifest=%s", os.path.join(out, "run_manifest.json"))
        print(json.dumps({
            "status": "COMPLETED",
            "out": out,
            "best_epoch": int(best_epoch),
            "selection_metric": str(args.select_metric),
            "selection_value": float(best_metric),
            "best_metrics": best_metrics,
            "checkpoint": checkpoint_info,
            "data": {"train_rows": data["train_total"], "val_rows": data["val_total"]},
        }, indent=2, sort_keys=True, default=_json_default))
        return 0
    except Exception as error:
        try:
            _atomic_write_json(os.path.join(out, "run_status.json"), {
                "status": "FAILED",
                "started_at": started_at,
                "finished_at": _utc_now(),
                "plan_sha256": plan.sha256,
                "seed": int(args.seed),
                "device": str(device),
                "error": repr(error),
            })
        except Exception:
            pass
        raise


# --------------------------------------------------------------------------- #
# Check mode
# --------------------------------------------------------------------------- #


def _run_check(args, logger):
    started_at = _utc_now()
    started = time.perf_counter()
    env = check_environment(require_cuda=bool(args.require_cuda), need_mne=True)
    cls, model_source, license_info = _load_official_class(args)
    model_info = inspect_model(cls)
    plan = load_plan(args.plan, args.expect_plan_sha256)
    train_rows, val_rows = _check_expected_totals(
        plan, args.expect_train_scorable, args.expect_val_scorable
    )
    if int(args.seed) != plan.seed or int(args.seed) != SEED:
        raise PlanError(
            "P_CLI_SEED", "CLI seed must equal the plan and protocol seed",
            {"cli": int(args.seed), "plan": plan.seed, "protocol": SEED},
        )
    logger.info("[check] plan=%s sha256=%s", plan.path, plan.sha256)
    logger.info("[check] train=%s", ",".join(plan.train_subjects))
    logger.info("[check] val=%s", ",".join(plan.val_subjects))
    logger.info("[check] model=%s sha256=%s MIT=%s params=%d",
                model_source["class"], model_source["model_sha256"],
                license_info["mit_ok"], model_info["n_parameters"])
    data = prepare_dataset(plan, args.sc_root, load_signals=False, logger=logger)
    if any(value <= 0 for value in data["totals"]["train"]["stage_counts"].values()):
        raise DataError("D_TRAIN_CLASS", "training split does not cover all five classes",
                        {"counts": data["totals"]["train"]["stage_counts"]})
    if any(value <= 0 for value in data["totals"]["val"]["stage_counts"].values()):
        raise DataError("D_VAL_CLASS", "validation split does not cover all five classes",
                        {"counts": data["totals"]["val"]["stage_counts"]})
    elapsed = time.perf_counter() - started
    report = {
        "schema": CHECK_SCHEMA,
        "status": "PASS",
        "started_at": started_at,
        "finished_at": _utc_now(),
        "elapsed_s": round(elapsed, 3),
        "plan": plan.summary(),
        "environment": env,
        "license": license_info,
        "model": dict(model_info, **{
            "model_path": model_source["model_path"],
            "model_sha256": model_source["model_sha256"],
            "model_sha256_match": model_source["model_sha256_match"],
            "expected_model_sha256": model_source["expected_model_sha256"],
        }),
        "input_contract": {
            "lead": LEAD,
            "fs_hz": NATIVE_FS_HZ,
            "epoch_seconds": EPOCH_SECONDS,
            "samples_per_epoch": SAMPLES_PER_EPOCH,
            "input_shape": [None, 1, SAMPLES_PER_EPOCH],
            "units": "uV (MNE EEG data-frame scaling; official AttnSleep path)",
            "resampling": "none; native 100 Hz",
            "filtering": "none",
            "normalisation": "none",
            "epoch_alignment": "PSG [i*30,(i+1)*30); same 30 s grid as the 200 Hz SIT-JEPA cache",
        },
        "recipe": _training_recipe(args),
        "split": {
            "train_subjects": list(plan.train_subjects),
            "val_subjects": list(plan.val_subjects),
            "union_subjects": sorted(set(plan.train_subjects) | set(plan.val_subjects),
                                     key=lambda item: int(item)),
            "n_subjects": len(set(plan.train_subjects) | set(plan.val_subjects)),
            "train_rows_from_plan": train_rows,
            "val_rows_from_plan": val_rows,
            "excluded_policy": "only the frozen 16; the other 29 SC subjects are untouched",
        },
        "data": {
            "train": data["totals"]["train"],
            "val": data["totals"]["val"],
            "nights": data["nights"],
            "elapsed_s": data["elapsed_s"],
        },
    }
    if args.report:
        _atomic_write_json(args.report, report)
        logger.info("[check] report=%s", os.path.abspath(os.path.expanduser(args.report)))
    logger.info("[check] PASS 32/32 nights; train rows=%d val rows=%d; %.1fs",
                train_rows, val_rows, elapsed)
    print(json.dumps(report, indent=2, sort_keys=True, default=_json_default))
    return 0


# --------------------------------------------------------------------------- #
# Synthetic self-check
# --------------------------------------------------------------------------- #


def _run_synthetic_check(args, logger):
    import torch
    import torch.nn as nn

    started = time.perf_counter()
    env = check_environment(require_cuda=False, need_mne=False)
    cls, model_source, license_info = _load_official_class(args)
    model_info = inspect_model(cls)
    torch.manual_seed(SEED)
    model = cls()
    model.apply(_weights_init_normal)
    model.eval()
    x = torch.randn(4, 1, SAMPLES_PER_EPOCH, dtype=torch.float32)
    captured = []
    handle = model.fc.register_forward_pre_hook(
        lambda _module, inputs: captured.append(inputs[0].detach().clone())
    )
    try:
        with torch.no_grad():
            output = model(x)
    finally:
        handle.remove()
    if tuple(output.shape) != (4, N_CLASSES):
        raise ModelError("M_SYN_OUTPUT", "synthetic output shape is not (4, 5)",
                         {"shape": list(output.shape)})
    if not bool(torch.isfinite(output).all()):
        raise ModelError("M_SYN_NAN", "synthetic output contains non-finite values")
    if not captured or tuple(captured[0].shape) != (4, 2400):
        raise ModelError("M_SYN_FEATURE", "pre-classifier hook did not capture (4, 2400)",
                         {"shapes": [list(item.shape) for item in captured]})
    feature_finite = bool(torch.isfinite(captured[0]).all())

    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    target = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = nn.CrossEntropyLoss()(logits, target)
    loss.backward()
    if not bool(torch.isfinite(loss)):
        raise ModelError("M_SYN_LOSS", "synthetic loss is non-finite")
    bad_gradients = []
    unused_gradients = []
    allowed_unused = set(_official_unused_parameter_names(model))
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            if name in allowed_unused:
                unused_gradients.append(name)
            else:
                bad_gradients.append(name)
            continue
        if not bool(torch.isfinite(parameter.grad).all()):
            bad_gradients.append(name)
    if bad_gradients:
        raise ModelError(
            "M_SYN_GRAD", "some trainable parameters have missing/non-finite gradients",
            {"parameters": bad_gradients, "allowed_unused": sorted(allowed_unused)},
        )

    annotations = [
        SimpleNamespace(onset=0.0, duration=60.0, description="Sleep stage W"),
        SimpleNamespace(onset=60.0, duration=30.0, description="Sleep stage 2"),
        SimpleNamespace(onset=90.0, duration=30.0, description="Sleep stage 3"),
        SimpleNamespace(onset=120.0, duration=30.0, description="Sleep stage 4"),
        SimpleNamespace(onset=150.0, duration=30.0, description="Sleep stage R"),
        SimpleNamespace(onset=180.0, duration=30.0, description="Sleep stage ?"),
        SimpleNamespace(onset=210.0, duration=30.0, description="Movement time"),
    ]
    decoded = decode_stage_vector(
        [item.onset for item in annotations],
        [item.duration for item in annotations],
        [item.description for item in annotations],
        10,
        offset_s=0.0,
    )
    expected = np.array([0, 0, 2, 3, 3, 4, -1, -1, -1, -1], dtype=np.int8)
    if not np.array_equal(decoded["y"], expected):
        raise ModelError(
            "M_SYN_LABEL", "synthetic stage mapping differs from the expected vector",
            {"actual": decoded["y"].tolist(), "expected": expected.tolist()},
        )
    if decoded["n_scorable"] != 6:
        raise ModelError("M_SYN_SCORABLE", "synthetic scorable count is not 6",
                         {"actual": decoded["n_scorable"]})
    digest = sha256_array_int8(decoded["y"])
    if digest != hashlib.sha256(expected.tobytes()).hexdigest():
        raise ModelError("M_SYN_DIGEST", "stage-vector digest is not stable")
    partial = decode_stage_vector(
        [0.0], [29.0], ["Sleep stage 1"], 1, offset_s=0.0,
    )
    if partial["y"].tolist() != [-1] or partial["n_scorable"] != 0:
        raise ModelError("M_SYN_PARTIAL", "partial coverage was scored",
                         {"actual": partial["y"].tolist()})
    weights = calc_class_weight([100, 200, 300, 400, 500])
    if len(weights) != N_CLASSES or not all(math.isfinite(value) for value in weights):
        raise ModelError("M_SYN_WEIGHTS", "class-weight formula did not produce five finite values",
                         {"weights": weights})
    elapsed = time.perf_counter() - started
    result = {
        "schema": "sit-jbhi-attnsleep-sc-synthetic-check-v1",
        "status": "PASS",
        "elapsed_s": round(elapsed, 3),
        "environment": env,
        "license": license_info,
        "model": dict(model_info, **{
            "model_path": model_source["model_path"],
            "model_sha256": model_source["model_sha256"],
            "model_sha256_match": model_source["model_sha256_match"],
        }),
        "checks": {
            "output_shape": [4, N_CLASSES],
            "loss": float(loss.item()),
            "all_used_trainable_gradients_finite": True,
            "unused_official_parameters": sorted(unused_gradients),
            "unused_official_parameters_reason": _UNUSED_PARAM_REASON,
            "pre_classifier_feature_shape": [4, 2400],
            "pre_classifier_feature_finite": feature_finite,
            "stage_vector": decoded["y"].tolist(),
            "stage_vector_sha256": digest,
            "stage_counts": decoded["stage_counts"],
            "partial_coverage_rejected": True,
            "class_weights_example": weights,
        },
    }
    if args.report:
        _atomic_write_json(args.report, result)
    logger.info("[synthetic] PASS model=%s params=%d loss=%.6f features=(4,2400)",
                model_source["model_sha256"], model_info["n_parameters"], float(loss.item()))
    print(json.dumps(result, indent=2, sort_keys=True, default=_json_default))
    return 0


# --------------------------------------------------------------------------- #
# Feature extraction
# --------------------------------------------------------------------------- #


def _run_extract(args, logger):
    import torch

    started_at = _utc_now()
    started = time.perf_counter()
    env = check_environment(require_cuda=False, need_mne=True)
    cls, model_source, license_info = _load_official_class(args)
    model_info = inspect_model(cls)
    plan = load_plan(args.plan, args.expect_plan_sha256)
    if int(args.seed) != plan.seed or int(args.seed) != SEED:
        raise PlanError("P_CLI_SEED", "CLI seed must equal the plan and protocol seed")
    split = str(args.split)
    if split not in ("train", "val"):
        raise ExtractError("X_SPLIT", "split must be train or val", {"split": split})
    if split == "val" and not bool(args.acknowledge_holdout_read):
        raise ExtractError(
            "X_HOLDOUT", "reading validation epochs requires --acknowledge-holdout-read",
            {"split": split},
        )
    if not args.checkpoint:
        raise ExtractError("X_CKPT", "--checkpoint is required")
    checkpoint_path = os.path.abspath(os.path.expanduser(str(args.checkpoint)))
    if not os.path.isfile(checkpoint_path):
        raise ExtractError("X_CKPT_MISSING", "checkpoint does not exist",
                           {"path": checkpoint_path})
    out = _out_dir(args.out, "--extract-representation")
    logger = _setup_logging(os.path.join(out, "extract.log"))
    device = _device_from_arg(args)
    logger.info("[extract] split=%s device=%s", split, device)
    logger.info("[extract] checkpoint=%s sha256=%s", checkpoint_path,
                sha256_file(checkpoint_path))
    model = cls()
    state_dict = _load_state_dict(checkpoint_path)
    try:
        model.load_state_dict(state_dict, strict=True)
    except Exception as error:
        raise ExtractError("X_CKPT_LOAD", "checkpoint does not load strictly into AttnSleep",
                           {"path": checkpoint_path, "error": repr(error)})
    model.to(device)
    model.eval()
    allowed = set(plan.train_subjects if split == "train" else plan.val_subjects)
    if args.subjects:
        selected = [_normalise_subject(item, "subjects") for item in
                    str(args.subjects).split(",") if item.strip()]
        outside = sorted(set(selected) - allowed)
        if outside:
            raise ExtractError("X_SUBJECTS", "requested subjects are outside the split",
                               {"split": split, "outside": outside})
        selected = set(selected)
    else:
        selected = allowed
    nights = [spec for spec in plan.nights if spec.subject in selected]
    if not nights:
        raise ExtractError("X_NO_NIGHTS", "no nights selected")
    captured = []
    handle = model.fc.register_forward_pre_hook(
        lambda _module, inputs: captured.append(inputs[0].detach().reshape(
            inputs[0].shape[0], -1).to("cpu", dtype=torch.float32))
    )
    files = []
    total_epochs = 0
    try:
        for spec in nights:
            report, y, block = verify_and_load_night(
                spec, args.sc_root, load_signal=True, logger=logger
            )
            mask = y >= 0
            x = block[mask]
            if x.shape[0] == 0:
                raise ExtractError(
                    "X_EMPTY", "night has no scorable epoch",
                    {"subject": spec.subject, "night": spec.night},
                )
            epoch_index = np.flatnonzero(mask).astype(np.int32)
            captured[:] = []
            with torch.no_grad():
                for start in range(0, x.shape[0], int(args.eval_batch_size)):
                    batch = torch.from_numpy(
                        np.ascontiguousarray(x[start:start + int(args.eval_batch_size), None, :])
                    ).to(device)
                    model(batch)
            if not captured:
                raise ExtractError("X_FEATURES", "no features captured")
            features = torch.cat(captured, dim=0).numpy().astype(np.float32)
            if features.shape != (x.shape[0], int(model_info["pre_classifier_feature_dim"])):
                raise ExtractError(
                    "X_FEATURE_SHAPE", "feature matrix has the wrong shape",
                    {"actual": list(features.shape),
                     "expected": [int(x.shape[0]), int(model_info["pre_classifier_feature_dim"])]},
                )
            if not np.all(np.isfinite(features)):
                raise ExtractError("X_FEATURE_NAN", "features contain non-finite values")
            filename = "features_%s_%s.npz" % (spec.subject, spec.night)
            path = os.path.join(out, filename)
            np.savez(
                path,
                features=features,
                epoch_index=epoch_index,
                subject=np.array(spec.subject),
                night=np.array(spec.night),
                split=np.array(split),
                feature_name=np.array("attnsleep_pre_classifier_flat"),
                feature_dim=np.array(int(features.shape[1]), dtype=np.int64),
                checkpoint_sha256=np.array(sha256_file(checkpoint_path)),
                model_sha256=np.array(model_source["model_sha256"]),
                plan_sha256=np.array(plan.sha256),
                n_epochs=np.array(int(features.shape[0]), dtype=np.int64),
                source_sha256=np.array(spec.source_sha256),
            )
            files.append({
                "file": filename,
                "subject": spec.subject,
                "night": spec.night,
                "n_epochs": int(features.shape[0]),
                "feature_shape": list(features.shape),
                "epoch_index_first": int(epoch_index[0]),
                "epoch_index_last": int(epoch_index[-1]),
                "sha256": sha256_file(path),
                "source_sha256": spec.source_sha256,
            })
            total_epochs += int(features.shape[0])
            logger.info("[extract] %s/%s features=%s sha256=%s", spec.subject,
                        spec.night, list(features.shape), files[-1]["sha256"])
    finally:
        handle.remove()
    manifest = {
        "schema": FEATURE_SCHEMA,
        "status": "COMPLETED",
        "started_at": started_at,
        "finished_at": _utc_now(),
        "elapsed_s": round(time.perf_counter() - started, 3),
        "split": split,
        "subjects": sorted(selected, key=lambda item: int(item)),
        "plan_sha256": plan.sha256,
        "seed": int(args.seed),
        "checkpoint": checkpoint_path,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "model": dict(model_info, **{
            "model_path": model_source["model_path"],
            "model_sha256": model_source["model_sha256"],
        }),
        "license": license_info,
        "environment": env,
        "feature_spec": {
            "name": "attnsleep_pre_classifier_flat",
            "dim": 2400,
            "meaning": "flattened pooled representation entering AttnSleep.fc; no classifier logits",
            "dtype": "float32",
            "labels_written": False,
        },
        "total_epochs": int(total_epochs),
        "files": files,
        "note": ("Training split extraction is label-safe. Validation extraction is "
                 "allowed only with --acknowledge-holdout-read and still writes no labels."),
    }
    _atomic_write_json(os.path.join(out, "extraction_manifest.json"), manifest)
    logger.info("[extract] done epochs=%d files=%d manifest=%s", total_epochs,
                len(files), os.path.join(out, "extraction_manifest.json"))
    print(json.dumps({
        "status": "COMPLETED",
        "out": out,
        "split": split,
        "total_epochs": int(total_epochs),
        "files": files,
        "manifest": os.path.join(out, "extraction_manifest.json"),
    }, indent=2, sort_keys=True, default=_json_default))
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Official AttnSleep supervised reference on the frozen 16-subject "
            "Sleep-EDF SC cohort (12 train / 4 validation; 29 untouched). "
            "Standalone: only --attnsleep-root/model/model.py is imported."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true",
                      help="validate environment, official model/licence, plan, EDF SHA/labels; no training")
    mode.add_argument("--synthetic-check", action="store_true",
                      help="synthetic model/gradient/feature/label-mapping self-check; no real data")
    mode.add_argument("--train", action="store_true", help="run supervised training (default mode)")
    mode.add_argument("--extract-representation", action="store_true",
                      help="write pre-classifier 2400-d features for a checkpoint and split")

    parser.add_argument("--plan", default=None, help="train_plan.json path")
    parser.add_argument("--plan-sha256", dest="expect_plan_sha256", default=None,
                        help="optional pinned SHA-256 of the plan file")
    parser.add_argument("--sc-root", default="~/data/sleep-edf/sleep-cassette",
                        help="directory containing the public SC EDF pairs")
    parser.add_argument("--attnsleep-root", default="~/code/AttnSleep",
                        help="official AttnSleep repository root (contains model/model.py and LICENSE)")
    parser.add_argument("--out", default=None, help="fresh output directory (train/extract)")
    parser.add_argument("--report", default=None, help="optional JSON report path (check/synthetic)")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda[:index]")
    parser.add_argument("--require-cuda", action="store_true",
                        help="fail if CUDA is unavailable")
    parser.add_argument("--seed", type=int, default=SEED, help="must equal the protocol seed")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--no-amsgrad", dest="amsgrad", action="store_false",
                        help="disable Adam amsgrad (official uses amsgrad)")
    parser.set_defaults(amsgrad=True)
    parser.add_argument("--lr-drop-epoch", type=int, default=10,
                        help="drop lr after this many epochs")
    parser.add_argument("--lr-after-drop", type=float, default=1e-4)
    parser.add_argument("--select-metric", default="val_loss",
                        choices=("val_loss", "val_accuracy", "val_macro_f1"),
                        help="validation-side checkpoint selection")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--expect-model-sha256", default=EXPECTED_MODEL_SHA256,
                        help="pin the official model/model.py SHA-256; 'none' skips")
    parser.add_argument("--expect-license-sha256", default=EXPECTED_LICENSE_SHA256,
                        help="pin the official LICENSE SHA-256; 'none' skips")
    parser.add_argument("--expect-train-scorable", type=int, default=None,
                        help="optional expected number of training rows")
    parser.add_argument("--expect-val-scorable", type=int, default=None,
                        help="optional expected number of validation rows")

    parser.add_argument("--checkpoint", default=None,
                        help="best_state_dict.pt for --extract-representation")
    parser.add_argument("--split", default="train", choices=("train", "val"),
                        help="split to extract; val requires --acknowledge-holdout-read")
    parser.add_argument("--subjects", default=None,
                        help="optional comma-separated subjects within the split")
    parser.add_argument("--acknowledge-holdout-read", action="store_true",
                        help="allow extraction from the validation split (no labels are written)")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    logger = _setup_logging()
    try:
        if args.synthetic_check:
            return _run_synthetic_check(args, logger)
        if args.check:
            return _run_check(args, logger)
        if args.extract_representation:
            return _run_extract(args, logger)
        # --train is the explicit default; no mode flag also trains.
        return _run_train(args, logger)
    except SitError as error:
        logger.error("%s", error)
        print(json.dumps(error.to_dict(), indent=2, sort_keys=True, default=_json_default))
        return int(error.exit_code)
    except Exception as error:
        logger.exception("unexpected failure")
        print(json.dumps({
            "status": "FAILED",
            "code": "E_UNEXPECTED",
            "message": repr(error),
        }, indent=2, sort_keys=True, default=_json_default))
        return 1


if __name__ == "__main__":
    sys.exit(main())