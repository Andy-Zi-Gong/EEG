#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Sleep-EDF SC PSG/Hypnogram epoch alignment (synthetic-bytes core only).

This module is the adapter between two EDF+ files:

  * the PSG file, whose header defines the epoch grid (record duration and
    record count) and whose channel label selects the signal;
  * the Hypnogram file, whose header defines the declared clock and whose
    'EDF Annotations' data records hold TAL onset/duration/text.

It deliberately does not open files, does not read PSG samples and has no
path-valued entry point.  Callers pass bytes.  The existing header audit
(scripts/sleep_edf_header_audit.py) is used for header parsing and for the
declared-clock comparison.

Temporal basis (no implicit zero)
--------------------------------
An annotation onset is seconds after the Hypnogram file's declared start
date/time; a PSG epoch k is seconds after the PSG file's declared start
date/time.  The mapping therefore uses

    psg_relative_onset = (hyp_start - psg_start) + tal_onset

with the delta taken from the two headers.  A differing declared start is
honoured instead of being forced to 0.  TAL onsets are read as seconds after
the Hypnogram header start (EDF+ 2.2.4), so the first TAL's '+' origin is a
consistency anchor and is never added a second time.  The first TAL of every
annotation record is the EDF+ timekeeping TAL; its '+' timestamp is checked
for monotonicity and for the declared record grid.  A missing or inconsistent
timekeeping TAL is a hard error, never a zero-filled alignment.  Header start
times are naive local wall clocks (EDF stores no timezone), so this is a
declared-clock derivation, not a verification that the scoring was performed
against this PSG's first sample.

Epoch semantics
---------------
Every PSG epoch position is retained.  Status is one of:

    SCORED       exactly one stage annotation covers the whole epoch
    PARTIAL      exactly one stage annotation covers only part of it
    GAP          no annotation covers it, but it lies in the Hypnogram span
    MOVEMENT     a 'Movement time' annotation touches it
    UNKNOWN      'Sleep stage ?', 'Sleep stage N', or an unmapped text
    AMBIGUOUS    more than one annotation touches it
    OUT_OF_RANGE no part of it lies in the Hypnogram span

Only SCORED epochs are eligible for label-aware downstream windows.  R&K
stages 3 and 4 are mapped to N3 (AASM merge), explicitly, in STAGE_TEXT_MAP.

The label-free helpers (label_free_windows) never receive a stage array.  The
label-aware helpers are named downstream_* and are not for pretraining.
"""

from __future__ import print_function

import os
import sys
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Optional, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts import sleep_edf_header_audit as audit  # noqa: E402

__all__ = [
    "DEFAULT_PSG_CHANNEL",
    "STAGE_W",
    "STAGE_N1",
    "STAGE_N2",
    "STAGE_N3",
    "STAGE_REM",
    "MOVEMENT",
    "UNKNOWN",
    "SLEEP_STAGES",
    "STATUS_SCORED",
    "STATUS_PARTIAL",
    "STATUS_GAP",
    "STATUS_MOVEMENT",
    "STATUS_UNKNOWN",
    "STATUS_AMBIGUOUS",
    "STATUS_OUT_OF_RANGE",
    "VALID_STATUSES",
    "STAGE_TEXT_MAP",
    "DECISION",
    "NON_INFERENCES",
    "AlignmentError",
    "TalFormatError",
    "AnnotationGeometryError",
    "EpochGridError",
    "HeaderBindingError",
    "Tal",
    "HypnogramTals",
    "Annotation",
    "EpochGrid",
    "EpochLabel",
    "AlignmentResult",
    "parse_annotation_record",
    "parse_hypnogram_tals",
    "canonical_stage",
    "build_epoch_grid",
    "align_pair",
    "align_pair_bytes",
    "label_free_windows",
    "downstream_windows",
    "downstream_scored_runs",
]

DEFAULT_PSG_CHANNEL = "EEG Fpz-Cz"

STAGE_W = "W"
STAGE_N1 = "N1"
STAGE_N2 = "N2"
STAGE_N3 = "N3"
STAGE_REM = "REM"
MOVEMENT = "MOVEMENT"
UNKNOWN = "UNKNOWN"

SLEEP_STAGES = (STAGE_W, STAGE_N1, STAGE_N2, STAGE_N3, STAGE_REM)

STATUS_SCORED = "SCORED"
STATUS_PARTIAL = "PARTIAL"
STATUS_GAP = "GAP"
STATUS_MOVEMENT = "MOVEMENT"
STATUS_UNKNOWN = "UNKNOWN"
STATUS_AMBIGUOUS = "AMBIGUOUS"
STATUS_OUT_OF_RANGE = "OUT_OF_RANGE"

VALID_STATUSES = (
    STATUS_SCORED,
    STATUS_PARTIAL,
    STATUS_GAP,
    STATUS_MOVEMENT,
    STATUS_UNKNOWN,
    STATUS_AMBIGUOUS,
    STATUS_OUT_OF_RANGE,
)

#: EDF+ standard PSG scoring texts -> canonical five-stage labels.
#: 3 and 4 are R&K stages; both map to N3 by the AASM merge.  This is a
#: convention applied by this adapter, not a fact recorded in the EDF+ file.
STAGE_TEXT_MAP = MappingProxyType(
    {
        "Sleep stage W": STAGE_W,
        "Sleep stage 1": STAGE_N1,
        "Sleep stage 2": STAGE_N2,
        "Sleep stage 3": STAGE_N3,
        "Sleep stage 4": STAGE_N3,
        "Sleep stage R": STAGE_REM,
        "Sleep stage N1": STAGE_N1,
        "Sleep stage N2": STAGE_N2,
        "Sleep stage N3": STAGE_N3,
        "Sleep stage N": UNKNOWN,
        "Sleep stage ?": UNKNOWN,
        "Movement time": MOVEMENT,
    }
)

_STAGE_TEXT_LOOKUP = MappingProxyType(
    {" ".join(text.lower().split()): stage for text, stage in STAGE_TEXT_MAP.items()}
)

DECISION = MappingProxyType(
    {
        "pairing_status": "NAME_LEVEL_ONLY",
        "clock_basis": "DECLARED_HEADERS_PLUS_TAL_TIMEKEEPING",
        "annotation_alignment": "DERIVED_NOT_VERIFIED",
        "epoch_grid": "PSG_HEADER_DERIVED",
        "invalid_epoch_policy": "RETAIN_POSITION_STRICT",
        "annotation_records_read": True,
        "psg_samples_read": False,
        "acceptance": None,
    }
)

NON_INFERENCES = (
    "equal declared start times do not prove the Hypnogram was scored "
    "against this PSG's first sample",
    "EDF startdate/starttime are naive local wall clocks; a DST change or a "
    "clock reset is not detected here",
    "a SCORED epoch means one stage annotation covers the full epoch; it does "
    "not mean the score is correct",
    "R&K 3/4 -> N3 is an adapter convention, not a field in the file",
    "this module reads annotation records only; PSG sample values and scoring "
    "quality are outside its scope",
)

_TOLERANCE = Fraction(1, 1000)

# EDF+ TAL separators expressed as byte values so the parser never depends on
# string escapes: 0x14 separates fields, 0x15 introduces the duration, and
# 0x00 terminates a TAL.
_FIELD_SEP = bytes((20,))
_DURATION_SEP = bytes((21,))
_TERMINATOR = bytes((0,))


class AlignmentError(Exception):
    """Base class; every structural failure carries a stable code."""

    code = "A0_EPOCH_ALIGN"

    def __init__(self, message, *, code=None, **detail):
        super(AlignmentError, self).__init__(message)
        self.code = code or type(self).code
        self.detail = dict(detail)

    def to_dict(self):
        return {"code": self.code, "message": str(self), "detail": dict(self.detail)}


class TalFormatError(AlignmentError):
    code = "A1_TAL_FORMAT"


class AnnotationGeometryError(AlignmentError):
    code = "A4_TAL_GEOMETRY"


class EpochGridError(AlignmentError):
    code = "A3_EPOCH_GRID"


class HeaderBindingError(AlignmentError):
    code = "A2_HEADER_BINDING"


# --------------------------------------------------------------------------- #
# TAL parsing
# --------------------------------------------------------------------------- #


def _fraction(text, what, **detail):
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        raise TalFormatError(
            "%s is not a decimal number: %r" % (what, text), field=what, raw=text, **detail
        )


@dataclass(frozen=True)
class Tal:
    """One EDF+ Time-stamped Annotations List, already decoded."""

    onset: Fraction
    duration: Optional[Fraction]
    texts: Tuple[str, ...]
    record_index: int
    is_timekeeping: bool

    def to_dict(self):
        return {
            "onset": str(self.onset),
            "duration": None if self.duration is None else str(self.duration),
            "texts": list(self.texts),
            "record_index": self.record_index,
            "is_timekeeping": self.is_timekeeping,
        }


def _parse_tal_chunk(chunk, record_index, tal_index):
    if not chunk:
        raise TalFormatError("empty TAL chunk", record_index=record_index, tal_index=tal_index)
    separator = chunk.find(_FIELD_SEP)
    if separator < 0:
        raise TalFormatError(
            "TAL has no annotation separator",
            record_index=record_index,
            tal_index=tal_index,
        )
    head = chunk[:separator]
    tail = chunk[separator + 1:]
    duration = None
    if _DURATION_SEP in head:
        onset_raw, duration_raw = head.split(_DURATION_SEP, 1)
        duration = _fraction(
            duration_raw.decode("ascii", "replace"),
            "TAL duration",
            record_index=record_index,
            tal_index=tal_index,
        )
        if duration < 0:
            raise TalFormatError(
                "TAL duration is negative",
                record_index=record_index,
                tal_index=tal_index,
            )
    else:
        onset_raw = head
    onset_text = onset_raw.decode("ascii", "replace")
    onset = _fraction(onset_text, "TAL onset", record_index=record_index, tal_index=tal_index)

    if tail.endswith(_FIELD_SEP):
        tail = tail[:-1]
    texts = []
    if tail:
        for raw in tail.split(_FIELD_SEP):
            if not raw:
                continue
            try:
                texts.append(raw.decode("utf-8"))
            except UnicodeDecodeError:
                raise TalFormatError(
                    "TAL text is not UTF-8", record_index=record_index, tal_index=tal_index
                )
    # The EDF+ timekeeping TAL is the first TAL of a data record and starts
    # with '+'.  It may carry an annotation text (event-defined record start),
    # so text presence is not used to reject it.
    is_timekeeping = tal_index == 0 and onset_text.startswith("+")
    return Tal(
        onset=onset,
        duration=duration,
        texts=tuple(texts),
        record_index=record_index,
        is_timekeeping=is_timekeeping,
    )


def parse_annotation_record(blob, record_index=0):
    """Parse one annotation data record (the bytes of one 'EDF Annotations' record).

    The first TAL must be the EDF+ timekeeping TAL (a '+' onset).  A record
    whose first TAL is not timekeeping is rejected rather than given origin 0.
    """
    blob = bytes(blob)
    chunks = [chunk for chunk in blob.split(_TERMINATOR) if chunk]
    if not chunks:
        raise TalFormatError("annotation record is empty", record_index=record_index)
    tals = [
        _parse_tal_chunk(chunk, record_index, tal_index)
        for tal_index, chunk in enumerate(chunks)
    ]
    if not tals[0].is_timekeeping:
        raise AnnotationGeometryError(
            "first TAL of an annotation record is not the EDF+ timekeeping TAL",
            code="A4_NO_TIMEKEEPING",
            record_index=record_index,
        )
    for tal_index, tal in enumerate(tals[1:], start=1):
        if not tal.texts:
            raise TalFormatError(
                "non-first TAL has no annotation text",
                record_index=record_index,
                tal_index=tal_index,
            )
    return tuple(tals)


@dataclass(frozen=True)
class HypnogramTals:
    """All TALs of a Hypnogram file plus the timekeeping geometry."""

    record_starts: Tuple[Fraction, ...]
    tals: Tuple[Tal, ...]
    geometry: str
    warnings: Tuple[str, ...]
    record_duration: Fraction
    #: Set only for a duration-0 annotation-only file, where record starts do
    #: not define a span: the span is the furthest annotation end.
    annotation_span_end: Optional[Fraction] = None

    @property
    def origin_seconds(self):
        return self.record_starts[0]

    @property
    def span_end_seconds(self):
        # Relative to the Hypnogram header start; gaps are included.
        if self.annotation_span_end is not None:
            return self.annotation_span_end
        return max(self.record_starts) + self.record_duration

    def to_dict(self):
        return {
            "record_starts": [str(value) for value in self.record_starts],
            "tal_count": len(self.tals),
            "geometry": self.geometry,
            "warnings": list(self.warnings),
        }


def parse_hypnogram_tals(records, record_duration, *, tolerance=_TOLERANCE):
    """Parse every annotation data record and validate EDF+ timekeeping.

    records is a sequence of per-record byte strings, in file order.
    record_duration is the Hypnogram header's record duration (Fraction or
    int).  The first timekeeping onset must be in [0, record_duration); record
    starts must be strictly increasing.  Contiguity is reported, not assumed:
    a gap becomes NONCONTIGUOUS and the unannotated epochs stay GAP.

    A duration of 0 with exactly one record is the EDF+ annotation-only shape
    (the PhysioNet Sleep-EDF Hypnograms): the timekeeping onset must be 0 and
    TAL onsets are then absolute seconds from the header start, so no record
    grid exists and geometry is SINGLE_RECORD.
    """
    duration = Fraction(record_duration)
    if duration < 0:
        raise AnnotationGeometryError(
            "record duration must be positive or 0 for an annotation-only file",
            record_duration=str(duration),
        )
    records = tuple(records)
    if not records:
        raise AnnotationGeometryError("no annotation data records", code="A4_NO_RECORDS")

    if duration == 0:
        if len(records) != 1:
            raise AnnotationGeometryError(
                "a duration-0 annotation-only file must have exactly one data record",
                code="A4_RECORD_GRID",
                records=len(records),
            )
        tals = parse_annotation_record(records[0], record_index=0)
        origin = tals[0].onset
        if origin != 0:
            raise AnnotationGeometryError(
                "annotation-only file must start with timekeeping onset 0",
                code="A4_TIMEKEEPING_ORIGIN",
                origin=str(origin),
            )
        span_end = Fraction(0)
        for tal in tals[1:]:
            end = tal.onset + (tal.duration if tal.duration is not None else 0)
            if end > span_end:
                span_end = end
        return HypnogramTals(
            record_starts=(Fraction(0),),
            tals=tuple(tals),
            geometry="SINGLE_RECORD",
            warnings=(),
            record_duration=Fraction(0),
            annotation_span_end=span_end,
        )

    starts = []
    tals = []
    for index, blob in enumerate(records):
        parsed = parse_annotation_record(blob, record_index=index)
        starts.append(parsed[0].onset)
        tals.extend(parsed)

    if not (0 <= starts[0] < duration):
        raise AnnotationGeometryError(
            "first timekeeping onset is outside [0, record_duration)",
            code="A4_TIMEKEEPING_ORIGIN",
            origin=str(starts[0]),
            record_duration=str(duration),
        )
    for index in range(1, len(starts)):
        if starts[index] <= starts[index - 1]:
            raise AnnotationGeometryError(
                "timekeeping onsets are not strictly increasing",
                code="A4_TIMEKEEPING_ORDER",
                record_index=index,
                previous=str(starts[index - 1]),
                current=str(starts[index]),
            )

    contiguous = all(
        abs((starts[index] - starts[0]) - index * duration) <= tolerance
        for index in range(len(starts))
    )
    geometry = "CONTIGUOUS" if contiguous else "NONCONTIGUOUS"
    warnings = []
    if not contiguous:
        warnings.append("NONCONTIGUOUS_RECORDS")
    if starts[0] != 0:
        warnings.append("NONZERO_TAL_ORIGIN")

    return HypnogramTals(
        record_starts=tuple(starts),
        tals=tuple(tals),
        geometry=geometry,
        warnings=tuple(warnings),
        record_duration=duration,
    )


# --------------------------------------------------------------------------- #
# Text mapping and annotation intervals
# --------------------------------------------------------------------------- #


def _split_linked_text(text):
    """Strip an optional EDF+ '@@signal-label' link; return (base, link)."""
    if "@@" in text:
        base, link = text.split("@@", 1)
        return base.strip(), link.strip() or None
    return text.strip(), None


def canonical_stage(text):
    """Return W/N1/N2/N3/REM/MOVEMENT/UNKNOWN, or None if the text is unmapped."""
    base, _link = _split_linked_text(text)
    key = " ".join(base.lower().split())
    return _STAGE_TEXT_LOOKUP.get(key)


@dataclass(frozen=True)
class Annotation:
    """One dated scoring annotation, seconds after the Hypnogram header start."""

    onset: Fraction
    duration: Fraction
    text: str
    stage: Optional[str]
    linked_channel: Optional[str]
    record_index: int

    @property
    def end(self):
        return self.onset + self.duration

    def to_dict(self):
        return {
            "onset": str(self.onset),
            "duration": str(self.duration),
            "text": self.text,
            "stage": self.stage,
            "linked_channel": self.linked_channel,
            "record_index": self.record_index,
        }


def _annotations_from_tals(tals, *, duration_policy, span_end, tolerance):
    if duration_policy not in ("require", "until_next"):
        raise ValueError("duration_policy must be 'require' or 'until_next'")

    entries = []
    for tal in tals:
        for text in tal.texts:
            entries.append((tal.onset, text, tal.duration, tal.record_index))
    entries.sort(key=lambda item: (item[0], item[1]))

    warnings = []
    annotations = []
    for index, (onset, text, duration, record_index) in enumerate(entries):
        base, linked = _split_linked_text(text)
        stage = canonical_stage(text)
        if stage is None:
            if duration is None or duration <= 0:
                warnings.append("UNDATED_NONSTAGE_TEXT")
                continue
            stage = UNKNOWN

        if duration is None or duration <= 0:
            if duration_policy == "require":
                raise TalFormatError(
                    "stage/movement annotation has no positive duration",
                    code="A5_ANNOTATION_DURATION",
                    text=text,
                    onset=str(onset),
                )
            next_onset = None
            for later_onset, _later_text, _d, _r in entries[index + 1:]:
                if later_onset > onset:
                    next_onset = later_onset
                    break
            if next_onset is None:
                next_onset = span_end
            duration = next_onset - onset
            if duration <= 0:
                raise TalFormatError(
                    "cannot infer a positive duration for annotation",
                    code="A5_ANNOTATION_DURATION",
                    text=text,
                    onset=str(onset),
                )
            warnings.append("INFERRED_DURATION")

        if onset < -tolerance:
            warnings.append("ANNOTATION_BEFORE_FILE_START")
        if onset + duration > span_end + tolerance:
            warnings.append("ANNOTATION_BEYOND_FILE_SPAN")

        annotations.append(
            Annotation(
                onset=onset,
                duration=duration,
                text=base,
                stage=stage,
                linked_channel=linked,
                record_index=record_index,
            )
        )
    return tuple(annotations), tuple(sorted(set(warnings)))


# --------------------------------------------------------------------------- #
# PSG epoch grid (label-free)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class EpochGrid:
    """PSG-derived grid.  Contains no Hypnogram information."""

    psg_channel: str
    channel_index: int
    epoch_seconds: Fraction
    record_duration: Fraction
    n_records: int
    n_epochs: int
    samples_per_record: int

    @property
    def sample_rate_hz(self):
        return Fraction(self.samples_per_record, 1) / self.record_duration

    def epoch_sample_bounds(self, index):
        if not 0 <= index < self.n_epochs:
            raise IndexError("epoch %r outside [0, %d)" % (index, self.n_epochs))
        start = Fraction(index) * self.epoch_seconds * self.sample_rate_hz
        end = Fraction(index + 1) * self.epoch_seconds * self.sample_rate_hz
        if start.denominator != 1 or end.denominator != 1:
            raise EpochGridError(
                "epoch does not map to an integer sample boundary",
                code="A3_SAMPLE_BOUNDARY",
                epoch=index,
            )
        return int(start), int(end)

    def to_dict(self):
        return {
            "psg_channel": self.psg_channel,
            "channel_index": self.channel_index,
            "epoch_seconds": str(self.epoch_seconds),
            "record_duration": str(self.record_duration),
            "n_records": self.n_records,
            "n_epochs": self.n_epochs,
            "samples_per_record": self.samples_per_record,
        }


def build_epoch_grid(psg_header, *, psg_channel=DEFAULT_PSG_CHANNEL, epoch_seconds=None):
    """Derive the epoch grid from the PSG header only.

    The epoch length defaults to the PSG record duration (30 s in Sleep-EDF SC,
    but not assumed here).  An explicit override must divide the record
    duration exactly.  psg_channel is an exact, stripped label match; a
    missing label is an error rather than a silent fallback.
    """
    if psg_header.single_annotation_channel:
        raise EpochGridError(
            "PSG has only an annotation channel; no signal channel to select",
            code="A3_PSG_ANNOTATION_ONLY",
        )
    labels = tuple(label.strip() for label in psg_header.labels)
    if psg_channel not in labels:
        raise EpochGridError(
            "PSG channel %r is absent" % (psg_channel,),
            code="A3_CHANNEL_ABSENT",
            psg_channel=psg_channel,
            labels=labels,
        )
    channel_index = labels.index(psg_channel)
    samples = psg_header.samples_per_record[channel_index]
    if samples <= 0:
        raise EpochGridError(
            "selected channel has no samples per record",
            code="A3_EMPTY_CHANNEL",
            psg_channel=psg_channel,
        )
    if psg_header.n_records < 0:
        raise EpochGridError(
            "PSG record count is unknown (-1)", code="A3_UNKNOWN_RECORD_COUNT"
        )
    duration = psg_header.record_duration
    if duration <= 0:
        raise EpochGridError("PSG record duration must be positive", code="A3_RECORD_DURATION")
    length = duration if epoch_seconds is None else Fraction(epoch_seconds)
    if length <= 0:
        raise EpochGridError("epoch length must be positive", code="A3_EPOCH_LENGTH")
    ratio = duration / length
    if ratio.denominator != 1:
        raise EpochGridError(
            "epoch length does not divide the PSG record duration",
            code="A3_EPOCH_RECORD_MISMATCH",
            epoch_seconds=str(length),
            record_duration=str(duration),
        )
    n_epochs = psg_header.n_records * int(ratio)
    return EpochGrid(
        psg_channel=psg_channel,
        channel_index=channel_index,
        epoch_seconds=length,
        record_duration=duration,
        n_records=psg_header.n_records,
        n_epochs=n_epochs,
        samples_per_record=samples,
    )


# --------------------------------------------------------------------------- #
# Alignment
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class EpochLabel:
    """One PSG epoch position; always present, even when invalid."""

    index: int
    start_seconds: Fraction
    end_seconds: Fraction
    status: str
    stage: Optional[str]
    coverage: Fraction
    texts: Tuple[str, ...]

    @property
    def valid_for_downstream(self):
        return self.status == STATUS_SCORED

    def to_dict(self):
        return {
            "index": self.index,
            "start_seconds": str(self.start_seconds),
            "end_seconds": str(self.end_seconds),
            "status": self.status,
            "stage": self.stage,
            "coverage": str(self.coverage),
            "texts": list(self.texts),
        }


@dataclass(frozen=True)
class AlignmentResult:
    """Epoch-aligned labels with an explicit validity status at every position."""

    grid: EpochGrid
    start_offset_seconds: Fraction
    tal_origin_seconds: Fraction
    tal_geometry: str
    epochs: Tuple[EpochLabel, ...]
    warnings: Tuple[str, ...]
    pair_start_relation: str

    @property
    def n_epochs(self):
        return len(self.epochs)

    def _count(self, status):
        return sum(1 for epoch in self.epochs if epoch.status == status)

    @property
    def n_scored(self):
        return self._count(STATUS_SCORED)

    @property
    def n_partial(self):
        return self._count(STATUS_PARTIAL)

    @property
    def n_gap(self):
        return self._count(STATUS_GAP)

    @property
    def n_movement(self):
        return self._count(STATUS_MOVEMENT)

    @property
    def n_unknown(self):
        return self._count(STATUS_UNKNOWN)

    @property
    def n_ambiguous(self):
        return self._count(STATUS_AMBIGUOUS)

    @property
    def n_out_of_range(self):
        return self._count(STATUS_OUT_OF_RANGE)

    def stage_counts(self):
        counts = {stage: 0 for stage in SLEEP_STAGES}
        for epoch in self.epochs:
            if epoch.status == STATUS_SCORED:
                counts[epoch.stage] += 1
        return counts

    def labels(self):
        """Per-position stage label or None.  Label-aware; downstream only."""
        return tuple(
            epoch.stage if epoch.status == STATUS_SCORED else None for epoch in self.epochs
        )

    def scored_runs(self, *, min_epochs=1):
        """Maximal contiguous SCORED runs as (start, stop) half-open indices.

        Label-aware and intended for downstream evaluation only.  Pretraining
        must use label_free_windows and must not call this method.
        """
        runs = []
        start = None
        for index, epoch in enumerate(self.epochs):
            if epoch.status == STATUS_SCORED:
                if start is None:
                    start = index
            elif start is not None:
                if index - start >= min_epochs:
                    runs.append((start, index))
                start = None
        if start is not None and len(self.epochs) - start >= min_epochs:
            runs.append((start, len(self.epochs)))
        return tuple(runs)

    def to_dict(self, *, include_epochs=False):
        payload = {
            "status": "SYNTHETIC_BYTES_ONLY_NOT_A_SCIENTIFIC_RESULT",
            "decision": dict(DECISION),
            "non_inferences": list(NON_INFERENCES),
            "grid": self.grid.to_dict(),
            "start_offset_seconds": str(self.start_offset_seconds),
            "tal_origin_seconds": str(self.tal_origin_seconds),
            "tal_geometry": self.tal_geometry,
            "pair_start_relation": self.pair_start_relation,
            "counts": {
                "scored": self.n_scored,
                "partial": self.n_partial,
                "gap": self.n_gap,
                "movement": self.n_movement,
                "unknown": self.n_unknown,
                "ambiguous": self.n_ambiguous,
                "out_of_range": self.n_out_of_range,
            },
            "stage_counts": self.stage_counts(),
            "warnings": list(self.warnings),
        }
        if include_epochs:
            payload["epochs"] = [epoch.to_dict() for epoch in self.epochs]
        return payload


def _datetime_delta_seconds(later, earlier):
    delta = later - earlier
    return (
        Fraction(delta.days * 86400 + delta.seconds)
        + Fraction(delta.microseconds, 1000000)
    )


def _classify_hits(index, start, end, hits, *, grid, hyp_start, hyp_end, tolerance):
    if len(hits) > 1:
        return EpochLabel(
            index=index,
            start_seconds=start,
            end_seconds=end,
            status=STATUS_AMBIGUOUS,
            stage=None,
            coverage=Fraction(0),
            texts=tuple(annotation.text for annotation, _overlap in hits),
        )
    if len(hits) == 1:
        annotation, overlap = hits[0]
        coverage = overlap / grid.epoch_seconds
        texts = (annotation.text,)
        if annotation.stage == MOVEMENT:
            status = STATUS_MOVEMENT
            stage = None
        elif annotation.stage == UNKNOWN:
            status = STATUS_UNKNOWN
            stage = None
        elif overlap >= grid.epoch_seconds - tolerance:
            status = STATUS_SCORED
            stage = annotation.stage
        else:
            status = STATUS_PARTIAL
            stage = annotation.stage
        return EpochLabel(
            index=index,
            start_seconds=start,
            end_seconds=end,
            status=status,
            stage=stage,
            coverage=coverage,
            texts=texts,
        )
    if end <= hyp_start + tolerance or start >= hyp_end - tolerance:
        status = STATUS_OUT_OF_RANGE
    else:
        status = STATUS_GAP
    return EpochLabel(
        index=index,
        start_seconds=start,
        end_seconds=end,
        status=status,
        stage=None,
        coverage=Fraction(0),
        texts=(),
    )


def align_pair(
    psg_header,
    hyp_header,
    annotation_records,
    *,
    psg_channel=DEFAULT_PSG_CHANNEL,
    epoch_seconds=None,
    duration_policy="require",
    coverage_tolerance=_TOLERANCE,
):
    """Align a Hypnogram's TALs to the PSG's own epoch grid.

    Parameters
    ----------
    psg_header, hyp_header : audit.EdfHeader
        Parsed headers (for example from audit.read_header or
        audit.parse_header).
    annotation_records : sequence of bytes
        One byte string per Hypnogram data record, in file order.
    psg_channel : str
        Exact PSG label; default is the protocol's Fpz-Cz, but any label in
        the header may be selected.
    epoch_seconds : int/Fraction/None
        Defaults to the PSG record duration; must divide it exactly.
    duration_policy : "require" | "until_next"
        "require" rejects a stage/movement TAL without a positive duration.
        "until_next" infers it from the next annotation onset (a real TAL
        timestamp), never from an implicit zero.
    coverage_tolerance : Fraction
        Residual at an epoch boundary treated as full coverage (default 1 ms).

    Returns
    -------
    AlignmentResult
        Every PSG epoch position is present.  Only SCORED is downstream-valid.
    """
    grid = build_epoch_grid(psg_header, psg_channel=psg_channel, epoch_seconds=epoch_seconds)
    if not hyp_header.is_edf_plus:
        raise HeaderBindingError(
            "Hypnogram is not EDF+", code="A2_HYP_NOT_EDF_PLUS", format=hyp_header.format
        )
    if not hyp_header.single_annotation_channel:
        raise HeaderBindingError(
            "Hypnogram does not have exactly one 'EDF Annotations' channel",
            code="A2_HYP_NOT_ANNOTATION_ONLY",
            labels=hyp_header.labels,
        )
    if hyp_header.n_records < 0:
        raise HeaderBindingError(
            "Hypnogram record count is unknown (-1)", code="A2_HYP_UNKNOWN_RECORD_COUNT"
        )
    records = tuple(bytes(record) for record in annotation_records)
    if len(records) != hyp_header.n_records:
        raise HeaderBindingError(
            "annotation record count does not match the Hypnogram header",
            code="A2_HYP_RECORD_COUNT",
            supplied=len(records),
            declared=hyp_header.n_records,
        )
    if psg_header.start_datetime is None or hyp_header.start_datetime is None:
        raise HeaderBindingError(
            "both files must declare a parseable start date/time; refusing to "
            "assume a zero offset",
            code="A2_NO_DECLARED_CLOCK",
        )

    parsed = parse_hypnogram_tals(records, hyp_header.record_duration)
    pair = audit.compare_pair(psg_header, hyp_header)
    if pair.start_offset_seconds is None:
        raise HeaderBindingError(
            "header audit could not compare the declared clocks",
            code="A2_NO_DECLARED_CLOCK",
        )
    delta = _datetime_delta_seconds(hyp_header.start_datetime, psg_header.start_datetime)
    if pair.start_offset_seconds != int(delta):
        raise HeaderBindingError(
            "header audit and local clock delta disagree",
            code="A2_CLOCK_DISAGREEMENT",
            audit_offset=pair.start_offset_seconds,
            local_offset=str(delta),
        )

    hyp_start = delta + parsed.record_starts[0]
    hyp_end = delta + parsed.span_end_seconds
    annotations, annotation_warnings = _annotations_from_tals(
        parsed.tals,
        duration_policy=duration_policy,
        span_end=parsed.span_end_seconds,
        tolerance=coverage_tolerance,
    )

    shifted = sorted(
        ((delta + annotation.onset, delta + annotation.end, annotation)
         for annotation in annotations),
        key=lambda item: item[0],
    )
    active = []
    next_annotation = 0
    epochs = []
    for index in range(grid.n_epochs):
        start = Fraction(index) * grid.epoch_seconds
        end = start + grid.epoch_seconds
        active = [item for item in active if item[1] > start + coverage_tolerance]
        while next_annotation < len(shifted) and shifted[next_annotation][0] < end:
            active.append(shifted[next_annotation])
            next_annotation += 1
        hits = []
        for annotation_start, annotation_end, annotation in active:
            overlap = min(end, annotation_end) - max(start, annotation_start)
            if overlap > coverage_tolerance:
                hits.append((annotation, overlap))
        epochs.append(
            _classify_hits(
                index,
                start,
                end,
                hits,
                grid=grid,
                hyp_start=hyp_start,
                hyp_end=hyp_end,
                tolerance=coverage_tolerance,
            )
        )

    warnings = tuple(sorted(set(parsed.warnings + annotation_warnings)))
    return AlignmentResult(
        grid=grid,
        start_offset_seconds=delta,
        tal_origin_seconds=parsed.origin_seconds,
        tal_geometry=parsed.geometry,
        epochs=tuple(epochs),
        warnings=warnings,
        pair_start_relation=pair.start_relation,
    )


def _header_from_file_bytes(blob, *, role):
    blob = bytes(blob)
    if len(blob) < audit.MAIN_HEADER_BYTES:
        raise HeaderBindingError(
            "file is shorter than an EDF preamble", code="A2_SHORT_FILE", size=len(blob)
        )
    raw = blob[audit.HEADER_BYTES_FIELD[0]:audit.HEADER_BYTES_FIELD[1]]
    try:
        declared = int(raw.decode("latin-1").strip())
    except ValueError:
        raise HeaderBindingError(
            "header_bytes field is not an integer", code="A2_HEADER_BYTES"
        )
    if declared < audit.MAIN_HEADER_BYTES or declared > audit.MAX_HEADER_BYTES:
        raise HeaderBindingError(
            "declared header length is outside the allowed range",
            code="A2_HEADER_BYTES",
            declared=declared,
        )
    if len(blob) < declared:
        raise HeaderBindingError(
            "file is shorter than its declared header", code="A2_SHORT_HEADER"
        )
    return audit.parse_header(blob[:declared], role=role)


def align_pair_bytes(
    psg_bytes,
    hyp_bytes,
    *,
    psg_channel=DEFAULT_PSG_CHANNEL,
    epoch_seconds=None,
    duration_policy="require",
    coverage_tolerance=_TOLERANCE,
):
    """Pure-bytes convenience wrapper; no path is accepted and no file is opened.

    The PSG data region is ignored.  Exactly the Hypnogram's declared
    annotation records are sliced; a short or overlong file is rejected.
    """
    psg = _header_from_file_bytes(psg_bytes, role="psg")
    hyp = _header_from_file_bytes(hyp_bytes, role="hypnogram")
    if hyp.n_records < 0:
        raise HeaderBindingError(
            "Hypnogram record count is unknown (-1)", code="A2_HYP_UNKNOWN_RECORD_COUNT"
        )
    record_bytes = hyp.record_bytes
    needed = hyp.header_bytes + hyp.n_records * record_bytes
    if len(hyp_bytes) != needed:
        raise HeaderBindingError(
            "Hypnogram byte length does not equal header + n_records * record_bytes",
            code="A2_HYP_LENGTH",
            actual=len(hyp_bytes),
            expected=needed,
        )
    records = []
    for index in range(hyp.n_records):
        start = hyp.header_bytes + index * record_bytes
        records.append(bytes(hyp_bytes[start:start + record_bytes]))
    return align_pair(
        psg,
        hyp,
        records,
        psg_channel=psg_channel,
        epoch_seconds=epoch_seconds,
        duration_policy=duration_policy,
        coverage_tolerance=coverage_tolerance,
    )


# --------------------------------------------------------------------------- #
# Window helpers: label-free pretraining vs label-aware downstream
# --------------------------------------------------------------------------- #


def label_free_windows(n_epochs, window_epochs, stride_epochs):
    """All geometric (start, stop) windows over the PSG grid.

    Deliberately takes an integer, not an AlignmentResult: pretraining must
    not read labels, and therefore must not call the downstream_* helpers.
    """
    n_epochs = int(n_epochs)
    window_epochs = int(window_epochs)
    stride_epochs = int(stride_epochs)
    if n_epochs < 0 or window_epochs <= 0 or stride_epochs <= 0:
        raise ValueError("n_epochs >= 0, window_epochs > 0, stride_epochs > 0 are required")
    if window_epochs > n_epochs:
        return ()
    return tuple(
        (start, start + window_epochs)
        for start in range(0, n_epochs - window_epochs + 1, stride_epochs)
    )


def _normalize_trim(trim_epochs):
    if isinstance(trim_epochs, tuple):
        if len(trim_epochs) != 2:
            raise ValueError("trim_epochs tuple must be (left, right)")
        left, right = int(trim_epochs[0]), int(trim_epochs[1])
    else:
        left = right = int(trim_epochs)
    if left < 0 or right < 0:
        raise ValueError("trim_epochs must be non-negative")
    return left, right


def downstream_windows(result, window_epochs, stride_epochs, *, trim_epochs=0):
    """Label-aware windows; every epoch in the window must be SCORED.

    trim_epochs is the optional downstream edge trim (an int for both
    edges or a (left, right) tuple).  Trimming happens only after the full
    window has been proven valid, so a trimmed window still cannot cross a
    GAP / MOVEMENT / UNKNOWN / PARTIAL / AMBIGUOUS / OUT_OF_RANGE epoch.
    This helper is downstream-only; pretraining uses label_free_windows.
    """
    if not isinstance(result, AlignmentResult):
        raise TypeError("downstream_windows needs an AlignmentResult")
    window_epochs = int(window_epochs)
    stride_epochs = int(stride_epochs)
    left, right = _normalize_trim(trim_epochs)
    if window_epochs <= 0 or stride_epochs <= 0:
        raise ValueError("window_epochs and stride_epochs must be positive")
    if left + right >= window_epochs:
        raise ValueError("trim_epochs leaves no epoch in the window")
    windows = []
    for start, stop in label_free_windows(len(result.epochs), window_epochs, stride_epochs):
        if all(epoch.status == STATUS_SCORED for epoch in result.epochs[start:stop]):
            windows.append((start + left, stop - right))
    return tuple(windows)


def downstream_scored_runs(result, *, min_epochs=1, trim_epochs=0):
    """Maximal SCORED runs with an optional downstream edge trim.

    Label-aware and downstream-only.  A run is never extended across an
    invalid epoch.
    """
    if not isinstance(result, AlignmentResult):
        raise TypeError("downstream_scored_runs needs an AlignmentResult")
    left, right = _normalize_trim(trim_epochs)
    runs = []
    for start, stop in result.scored_runs(min_epochs=min_epochs + left + right):
        trimmed = (start + left, stop - right)
        if trimmed[1] - trimmed[0] >= min_epochs:
            runs.append(trimmed)
    return tuple(runs)
