#!/usr/bin/env python
"""Sleep-EDF SC header-only audit: PSG vs Hypnogram *declared* clocks.

Status: Phase 0 engineering scaffold. This module is NOT a protocol decision, is
NOT wired into any loader, and does NOT touch a real recording.

What it does
  Reads exactly the EDF/EDF+ header of a PSG and of the matching Hypnogram file
  and parses only the fields needed for a clock question:
  version, declared start date/time, header length, record count, record
  duration, number of signals, per-signal labels and samples-per-record.
  Two header layouts are accepted: the standard signal-major layout and the
  field-major layout used by the PhysioNet Sleep-EDF sleep-cassette release
  (official v1.0.0 bytes are field-major; the parsed layout is reported as
  EdfHeader.layout). A duration-0 single-record 'EDF Annotations' file is the
  EDF+ annotation-only Hypnogram shape: it is accepted and marked
  EdfHeader.annotation_only, and its total_duration is None because no record
  grid exists.
  It then compares the two *declared* start datetimes and reports the result as
  aggregate distributions only (counts per bucket, never per-file rows).

What it never does
  * Never reads a data record and never reads a TAL (annotations). The read is
    bounded to the header region and the bound is checked before every read.
  * Never reports per-case paths, subject ids, or raw header text.
  * Never decides that a pairing is accepted, that the clocks are aligned, or
    that annotations match. Equal record counts, equal record durations, or
    byte-identical EDF+ headers are all insufficient, by construction: the
    fixed DECISION block below cannot be changed by any argument.

Interpretation limits (authoritative, not advisory)
  * EDF+ defines an annotation onset as seconds relative to the start date/time
    in the header of *that* file (www.edfplus.info/specs/edfplus.html). So a
    Hypnogram onset is anchored to the Hypnogram header, not to the PSG.
  * The EDF FAQ (Q16) only *recommends* copying the recorded file's start
    date/time into the analysis file; a convention is not a guarantee.
  * Therefore this module reports DECLARED_HEADERS_ONLY. Whether the two files
    share a time origin in this release stays UNVERIFIED until both headers are
    read under an explicit authorization *and* the annotation layer is checked
    separately (which is label access and out of scope here).

Safety rails
  * HeaderReadAuthority defaults to refusing every path. Real-data roots are
    refused unless real_data_authorized=True *and* the root is named explicitly.
    Containment uses the resolved real path (symlinks and Windows junctions are
    followed) for the target and for every root, so a junction cannot smuggle a
    forbidden root into an authorized one. This is an in-process guard, not an
    OS boundary (same honest limit as the F12 prototype): code that calls open()
    directly bypasses it, and a link swapped between check and open is not seen.
  * FileByteSource uses io.FileIO (unbuffered), so the bytes that leave the disk
    are the requested header bytes: open(path, "rb") would fill an 8 KiB block
    and touch the first data record through the OS cache. FileByteSource exposes
    os_position (kernel offset) and is_unbuffered so a test can prove it.
  * Fail-closed: a malformed or truncated header raises a typed error carrying a
    stable code, and the byte budget is checked before the second read.
"""

from __future__ import annotations

import datetime
import hashlib
import io
import json
import os
import re
import sys
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "MAIN_HEADER_BYTES",
    "SIGNAL_HEADER_BYTES",
    "MAX_SIGNALS",
    "MAX_HEADER_BYTES",
    "LAYOUT_SIGNAL_MAJOR",
    "LAYOUT_FIELD_MAJOR",
    "DEFAULT_FORBIDDEN_ROOTS",
    "DECISION",
    "NON_INFERENCES",
    "HeaderAuditError",
    "HeaderReadError",
    "HeaderFieldError",
    "HeaderPolicyError",
    "HeaderBudgetError",
    "EdfHeader",
    "HeaderInspection",
    "HeaderReadAuthority",
    "ByteSource",
    "BytesByteSource",
    "FileByteSource",
    "parse_header",
    "inspect_source",
    "read_header",
    "PairHeaderDelta",
    "compare_pair",
    "aggregate_deltas",
    "synthetic_edf_bytes",
    "main",
]

# --------------------------------------------------------------------------- #
# Layout constants (EDF / EDF+, main header field order)
# --------------------------------------------------------------------------- #

MAIN_HEADER_BYTES = 256
SIGNAL_HEADER_BYTES = 256

#: Real Sleep-EDF SC PSG files carry roughly 10-16 signals; 256 is a ceiling that
#: keeps the worst-case header read at 65,792 bytes even for a corrupt ns field.
MAX_SIGNALS = 256
MAX_HEADER_BYTES = MAIN_HEADER_BYTES + SIGNAL_HEADER_BYTES * MAX_SIGNALS

VERSION = (0, 8)
PATIENT = (8, 88)
RECORDING = (88, 168)
STARTDATE = (168, 176)
STARTTIME = (176, 184)
HEADER_BYTES_FIELD = (184, 192)
RESERVED = (192, 236)
N_RECORDS = (236, 244)
RECORD_DURATION = (244, 252)
N_SIGNALS = (252, 256)

#: Per-signal block: label(16) transducer(80) unit(8) phys-min(8) phys-max(8)
#: digital-min(8) digital-max(8) prefilter(80) samples-per-record(8) reserved(32).
SIGNAL_LABEL = (0, 16)
SIGNAL_SAMPLES = (216, 224)

#: Standard EDF is signal-major: 256 bytes per signal.  The PhysioNet Sleep-EDF
#: sleep-cassette release is field-major instead: all labels (16*n), then all
#: transducers (80*n), then all unit (8*n), phys-min, phys-max, digital-min,
#: digital-max, all prefiltering (80*n), all samples-per-record (8*n) and all
#: reserved (32*n).  The first 2048 bytes of SC4001E0-PSG.edf are byte-identical
#: to the official v1.0.0 object, so this is the dataset's real layout.
LAYOUT_SIGNAL_MAJOR = "SIGNAL_MAJOR"
LAYOUT_FIELD_MAJOR = "FIELD_MAJOR"

_SIGNAL_FIELD_OFFSETS = {
    "label": SIGNAL_LABEL[0],
    "transducer": 16,
    "dimension": 96,
    "physical_min": 104,
    "physical_max": 112,
    "digital_min": 120,
    "digital_max": 128,
    "prefilter": 136,
    "samples": SIGNAL_SAMPLES[0],
    "reserved": 224,
}

_FIELD_MAJOR_WIDTHS = (
    ("label", 16),
    ("transducer", 80),
    ("dimension", 8),
    ("physical_min", 8),
    ("physical_max", 8),
    ("digital_min", 8),
    ("digital_max", 8),
    ("prefilter", 80),
    ("samples", 8),
    ("reserved", 32),
)


def _field_major_offsets(n_signals):
    """Return {field_name: offset} for a field-major header of n_signals."""
    offsets = {}
    cursor = MAIN_HEADER_BYTES
    for name, width in _FIELD_MAJOR_WIDTHS:
        offsets[name] = cursor
        cursor += width * n_signals
    return offsets

#: Documented local intake root for this dataset (metadata only in this module).
DEFAULT_FORBIDDEN_ROOTS = (r"E:\data\dataset_EEG\sleep-edf",)

_ROLES = ("psg", "hypnogram", "unknown")

_STARTDATE_RE = re.compile(r"\A(\d{2})\.(\d{2})\.(\d{2})\Z")
_STARTTIME_RE = re.compile(r"\A(\d{2})\.(\d{2})\.(\d{2})\Z")
_INT_RE = re.compile(r"\A[+-]?\d+\Z")

#: Fixed, unchangeable statement of what a header comparison establishes.
#: MappingProxyType so that no caller (and no test) can quietly upgrade it.
DECISION = MappingProxyType(
    {
        "pairing_status": "NAME_LEVEL_ONLY",
        "clock_relation": "DECLARED_HEADERS_ONLY",
        "annotation_alignment": "NOT_VERIFIED",
        "epoch_grid": "NOT_VERIFIED",
        "data_records_read": False,
        "tal_read": False,
    }
)

NON_INFERENCES = (
    "equal record counts or equal record durations do NOT establish a shared "
    "time origin for the two files",
    "byte-identical EDF+ headers do NOT establish that annotation onsets line up "
    "with PSG samples",
    "a zero declared start offset is a header fact about two headers; it is not a "
    "verification of the annotation layer",
    "this module reads no data record and no TAL, so the epoch grid, the stage "
    "strings and the label placement all remain unverified",
    "pairing stays NAME_LEVEL_ONLY; no function here can set it to accepted",
)


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class HeaderAuditError(Exception):
    """Base class; every failure carries a stable check code."""

    code = "H0_HEADER_AUDIT"

    def __init__(self, message, *, code=None, **detail):
        super().__init__(message)
        self.code = code or type(self).code
        self.detail = dict(detail)

    def to_dict(self):
        return {"code": self.code, "message": str(self), "detail": dict(self.detail)}


class HeaderReadError(HeaderAuditError):
    """The header region could not be read within its declared bounds."""

    code = "H1_HEADER_REGION"


class HeaderFieldError(HeaderAuditError):
    """A header field is present but cannot be interpreted."""

    code = "H2_HEADER_FIELD"


class HeaderBudgetError(HeaderAuditError):
    """The declared header region exceeds the hard byte ceiling."""

    code = "B1_HEADER_BUDGET"


class HeaderPolicyError(HeaderAuditError):
    """Reading this path is not authorized by the active authority."""

    code = "P3_NOT_AUTHORIZED"


# --------------------------------------------------------------------------- #
# Field decoding
# --------------------------------------------------------------------------- #


def _text(raw):
    return raw.decode("latin-1", "replace").strip()


def _int_field(raw, name, code):
    text = _text(raw)
    if not _INT_RE.match(text):
        raise HeaderFieldError(
            "field %s is not an integer: %r" % (name, text), code=code, field=name, raw=text
        )
    return int(text)


def _try_int(raw):
    """Return the integer value of a field, or None when it is not an integer."""
    text = _text(raw)
    return int(text) if _INT_RE.match(text) else None


def _frac_field(raw, name, code):
    text = _text(raw)
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        raise HeaderFieldError(
            "field %s is not a decimal number: %r" % (name, text), code=code, field=name, raw=text
        )


def _digest(raw):
    return hashlib.sha256(raw.strip()).hexdigest()[:16]


def _edf_datetime(startdate, starttime):
    """Decode the declared local wall clock.

    EDF stores two-digit years; the documented convention is 85-99 -> 1985-1999
    and 00-84 -> 2000-2084. The result is a naive local time: it is a wall clock
    from the recording site, not UTC, and it is not a timezone-aware instant.
    """
    date_match = _STARTDATE_RE.match(startdate)
    if date_match is None:
        raise HeaderFieldError(
            "startdate is not dd.mm.yy: %r" % (startdate,), code="H4_START_DATE", field="startdate"
        )
    time_match = _STARTTIME_RE.match(starttime)
    if time_match is None:
        raise HeaderFieldError(
            "starttime is not hh.mm.ss: %r" % (starttime,), code="H4_START_DATE", field="starttime"
        )
    day, month, short_year = (int(part) for part in date_match.groups())
    hour, minute, second = (int(part) for part in time_match.groups())
    year = 1900 + short_year if short_year >= 85 else 2000 + short_year
    try:
        return datetime.datetime(year, month, day, hour, minute, second)
    except ValueError as error:
        raise HeaderFieldError(
            "declared start date/time does not exist: %s %s (%s)"
            % (startdate, starttime, error),
            code="H4_START_DATE",
            startdate=startdate,
            starttime=starttime,
        )


def _format_of(reserved, version):
    head = reserved.strip().upper()
    if head.startswith("EDF+C"):
        return "EDF+C"
    if head.startswith("EDF+D"):
        return "EDF+D"
    if head.startswith("EDF+"):
        return "EDF+?"
    return "EDF" if version.strip() == "0" else "EDF?"


# --------------------------------------------------------------------------- #
# Byte sources
# --------------------------------------------------------------------------- #


class ByteSource:
    """Minimal random-access byte source; size is a metadata query only."""

    @property
    def size(self):
        raise NotImplementedError

    def read_at(self, offset, count):
        raise NotImplementedError

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


class BytesByteSource(ByteSource):
    """In-memory container, used by hand-built fixtures and fault injection."""

    def __init__(self, data):
        self._data = bytes(data)

    @property
    def size(self):
        return len(self._data)

    def read_at(self, offset, count):
        if offset < 0 or count < 0:
            raise HeaderReadError("negative read request: offset=%d count=%d" % (offset, count))
        return self._data[offset:offset + count]


class FileByteSource(ByteSource):
    """Unbuffered read-only handle; no Python-level readahead is possible.

    Opened with io.FileIO (a raw stream) rather than open(path, "rb"): a
    buffered reader fills an 8 KiB block on the first logical read, so a
    512-byte header request can pull the first data record off the disk even
    though Python only returns header bytes. os_position exposes the kernel file
    offset, so a test can prove that no such readahead happened.

    A short read is retried only forward, never backwards, so the requested
    window is an upper bound on what leaves the disk.
    """

    def __init__(self, path):
        self._handle = io.FileIO(path, "rb")

    @property
    def size(self):
        return os.fstat(self._handle.fileno()).st_size

    @property
    def os_position(self):
        """Kernel-level file offset: bytes actually pulled through the OS."""
        return os.lseek(self._handle.fileno(), 0, os.SEEK_CUR)

    @property
    def is_unbuffered(self):
        """True only for a raw stream; a BufferedReader here would be a defect."""
        return isinstance(self._handle, io.FileIO)

    def read_at(self, offset, count):
        if offset < 0 or count < 0:
            raise HeaderReadError("negative read request: offset=%d count=%d" % (offset, count))
        self._handle.seek(offset)
        chunks = []
        remaining = count
        while remaining > 0:
            chunk = self._handle.read(remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def close(self):
        if not self._handle.closed:
            self._handle.close()


# --------------------------------------------------------------------------- #
# Path authority (deny by default)
# --------------------------------------------------------------------------- #


def _normalize_path(path):
    """Resolve to the real target before any containment test.

    os.path.realpath is what resolves symlinks and, on Windows, directory
    junctions (os.path.abspath alone does not: a junction planted inside an
    authorized root would otherwise pass as that root's own subtree).
    """
    expanded = os.path.expanduser(str(path))
    try:
        resolved = os.path.realpath(expanded)
    except OSError:
        resolved = expanded
    return os.path.normcase(os.path.abspath(resolved))


def _within(target, root):
    return target == root or target.startswith(root + os.sep)


_WINDOWS = sys.platform == "win32"

#: FILE_ATTRIBUTE_REPARSE_POINT: a directory junction is a reparse point.
_REPARSE_POINT_ATTRIBUTE = 0x400

#: os.path.realpath follows junctions only from Python 3.8 on Windows. Older
#: interpreters cannot resolve them at all, so every path that would need it is
#: refused instead of being compared by its spelled form.
_CAN_RESOLVE_REPARSE = not _WINDOWS or sys.version_info >= (3, 8)


def _unresolved_reparse_component(path):
    """Return the first path component that is an unresolvable reparse point."""
    current = os.path.abspath(os.path.expanduser(str(path)))
    while True:
        try:
            attributes = os.lstat(current).st_file_attributes
        except (OSError, AttributeError):
            attributes = 0
        if attributes & _REPARSE_POINT_ATTRIBUTE:
            return current
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent


@dataclass(frozen=True)
class HeaderReadAuthority:
    """Deny-by-default permission to read header bytes from a path.

    The empty instance refuses every path, so an accidental call with a real
    directory fails closed instead of opening a recording. Naming a root and
    setting real_data_authorized=True are two separate steps on purpose: the
    default deployment is synthetic or dry-run only.

    Containment is judged on the resolved real path of both the target and every
    root, so a symlink or a Windows junction cannot smuggle a forbidden root
    inside an authorized one. Residual limit: this is a check-time resolution,
    so a link swapped between check and open (TOCTOU) is not covered; it is a
    convenience guard, not an OS boundary.
    """

    real_data_authorized: bool = False
    authorized_roots: Tuple[str, ...] = ()
    forbidden_roots: Tuple[str, ...] = DEFAULT_FORBIDDEN_ROOTS

    def check(self, path):
        if not _CAN_RESOLVE_REPARSE:
            blocked = _unresolved_reparse_component(path)
            if blocked is not None:
                raise HeaderPolicyError(
                    "refusing a path that crosses a junction this interpreter cannot "
                    "resolve; Python 3.8 or newer is required for junction-aware "
                    "containment on Windows",
                    code="P2_REPARSE_UNRESOLVED",
                    component=blocked,
                )
        target = _normalize_path(path)
        roots = tuple(
            root for root in (_normalize_path(item) for item in self.authorized_roots) if root
        )
        forbidden = tuple(
            root for root in (_normalize_path(item) for item in self.forbidden_roots) if root
        )

        if not self.real_data_authorized:
            for root in forbidden:
                if _within(target, root):
                    raise HeaderPolicyError(
                        "refusing real-data header read under %r; no real-run authorization "
                        "is active" % (root,),
                        code="P1_REAL_DATA_REFUSED",
                        root=root,
                    )
        if not any(_within(target, root) for root in roots):
            raise HeaderPolicyError(
                "path is outside every authorized root; nothing is authorized by default",
                code="P3_NOT_AUTHORIZED",
            )


# --------------------------------------------------------------------------- #
# Parsed header
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class EdfHeader:
    """Header facts only. Raw patient/recording text is reduced to digests."""

    role: str
    format: str
    version: str
    n_signals: int
    header_bytes: int
    n_records: int
    record_duration: Fraction
    start_decl: str
    start_datetime: Optional[datetime.datetime]
    labels: Tuple[str, ...]
    samples_per_record: Tuple[int, ...]
    patient_digest: str
    recording_digest: str
    reserved: str
    layout: str = LAYOUT_SIGNAL_MAJOR

    @property
    def record_duration_seconds(self):
        return float(self.record_duration)

    @property
    def record_bytes(self):
        return 2 * sum(self.samples_per_record)

    @property
    def annotation_only(self):
        """True for the EDF+ single-record annotation-only shape (duration 0)."""
        return (
            self.record_duration == 0
            and self.n_records == 1
            and self.n_signals == 1
            and bool(self.labels)
            and self.labels[0].strip().lower().startswith("edf annotations")
        )

    @property
    def total_duration(self):
        if self.n_records < 0 or self.annotation_only:
            return None
        return self.record_duration * self.n_records

    @property
    def total_duration_seconds(self):
        total = self.total_duration
        return None if total is None else float(total)

    @property
    def expected_file_size(self):
        if self.n_records < 0:
            return None
        return self.header_bytes + self.n_records * self.record_bytes

    @property
    def is_edf_plus(self):
        return self.format.startswith("EDF+")

    @property
    def version_ok(self):
        return self.version.strip() == "0"

    @property
    def single_annotation_channel(self):
        return self.n_signals == 1 and self.labels[0].strip().lower().startswith("edf annotations")

    def to_dict(self):
        return {
            "role": self.role,
            "format": self.format,
            "version": self.version,
            "n_signals": self.n_signals,
            "header_bytes": self.header_bytes,
            "n_records": self.n_records,
            "record_duration": str(self.record_duration),
            "record_duration_seconds": self.record_duration_seconds,
            "total_duration_seconds": self.total_duration_seconds,
            "start_decl": self.start_decl,
            "labels": list(self.labels),
            "samples_per_record": list(self.samples_per_record),
            "record_bytes": self.record_bytes,
            "is_edf_plus": self.is_edf_plus,
            "single_annotation_channel": self.single_annotation_channel,
            "annotation_only": self.annotation_only,
            "layout": self.layout,
            "patient_digest": self.patient_digest,
            "recording_digest": self.recording_digest,
        }


@dataclass(frozen=True)
class HeaderInspection:
    """One header read: parsed facts, exact bytes read, file size, geometry."""

    header: EdfHeader
    bytes_read: int
    file_size: int
    geometry_matches_file_size: Optional[bool]

    def to_dict(self):
        payload = self.header.to_dict()
        payload.update(
            {
                "bytes_read": self.bytes_read,
                "file_size": self.file_size,
                "geometry_matches_file_size": self.geometry_matches_file_size,
            }
        )
        return payload


# --------------------------------------------------------------------------- #
# Header parsing and bounded reading
# --------------------------------------------------------------------------- #


def _preamble_layout(preamble):
    """Return (n_signals, declared header_bytes); fails closed on inconsistency.

    Order matters: the byte ceiling is enforced on the declared length *before*
    the signal count is trusted and before any second read is attempted, so a
    corrupt header can never widen the read window.
    """
    n_signals = _int_field(preamble[N_SIGNALS[0]:N_SIGNALS[1]], "n_signals", "H5_SIGNAL_COUNT")
    declared = _int_field(
        preamble[HEADER_BYTES_FIELD[0]:HEADER_BYTES_FIELD[1]], "header_bytes", "H3_HEADER_BYTES"
    )
    if declared > MAX_HEADER_BYTES:
        raise HeaderBudgetError(
            "declared header region %d exceeds the hard ceiling %d" % (declared, MAX_HEADER_BYTES),
            code="B1_HEADER_BUDGET",
            declared=declared,
            ceiling=MAX_HEADER_BYTES,
        )
    if not 1 <= n_signals <= MAX_SIGNALS:
        raise HeaderFieldError(
            "signal count %d outside supported range [1, %d]" % (n_signals, MAX_SIGNALS),
            code="H5_SIGNAL_COUNT",
            n_signals=n_signals,
        )
    expected = MAIN_HEADER_BYTES + SIGNAL_HEADER_BYTES * n_signals
    if declared != expected:
        raise HeaderFieldError(
            "header_bytes field is %d but %d signals imply %d bytes"
            % (declared, n_signals, expected),
            code="H3_HEADER_BYTES",
            declared=declared,
            expected=expected,
        )
    return n_signals, declared


def _detect_layout(blob, n_signals):
    """Return the header layout, or None when neither layout validates.

    Standard signal-major is preferred, so a standard file keeps its previous
    behaviour.  Field-major is accepted only when every field-major label is
    non-empty and every field-major samples field is a non-negative integer;
    otherwise the caller raises the original H8 error from the standard path.
    """
    for index in range(n_signals):
        start = MAIN_HEADER_BYTES + SIGNAL_HEADER_BYTES * index + SIGNAL_SAMPLES[0]
        value = _try_int(blob[start:start + 8])
        if value is None or value < 0:
            break
    else:
        return LAYOUT_SIGNAL_MAJOR
    offsets = _field_major_offsets(n_signals)
    label_start = offsets["label"]
    samples_start = offsets["samples"]
    for index in range(n_signals):
        label = blob[
            label_start + SIGNAL_LABEL[1] * index:
            label_start + SIGNAL_LABEL[1] * (index + 1)
        ]
        if not _text(label):
            return None
        value = _try_int(blob[samples_start + 8 * index:samples_start + 8 * index + 8])
        if value is None or value < 0:
            return None
    return LAYOUT_FIELD_MAJOR


def parse_header(blob, *, role="unknown"):
    """Parse exactly one header region (256 + 256 * n_signals bytes).

    Only the fields needed for the clock question are decoded; per-signal
    physical ranges, units and prefilter text are not interpreted here. A value
    that is present but uninterpretable raises rather than being guessed.
    """
    if role not in _ROLES:
        raise ValueError("role must be one of %r" % (_ROLES,))
    blob = bytes(blob)
    if len(blob) < MAIN_HEADER_BYTES:
        raise HeaderReadError(
            "header region is %d bytes, below the %d-byte preamble"
            % (len(blob), MAIN_HEADER_BYTES),
            code="H1_HEADER_SHORT",
            got=len(blob),
        )
    n_signals, declared = _preamble_layout(blob[:MAIN_HEADER_BYTES])
    if len(blob) != declared:
        raise HeaderReadError(
            "header region is %d bytes but the preamble declares %d" % (len(blob), declared),
            code="H1_HEADER_LENGTH",
            got=len(blob),
            declared=declared,
        )

    version = _text(blob[VERSION[0]:VERSION[1]])
    startdate = _text(blob[STARTDATE[0]:STARTDATE[1]])
    starttime = _text(blob[STARTTIME[0]:STARTTIME[1]])
    reserved = _text(blob[RESERVED[0]:RESERVED[1]])
    n_records = _int_field(blob[N_RECORDS[0]:N_RECORDS[1]], "n_records", "H6_RECORD_COUNT")
    if n_records < -1:
        raise HeaderFieldError(
            "record count %d is below the -1 sentinel" % n_records,
            code="H6_RECORD_COUNT",
            n_records=n_records,
        )
    duration = _frac_field(
        blob[RECORD_DURATION[0]:RECORD_DURATION[1]], "record_duration", "H7_RECORD_DURATION"
    )
    if duration < 0:
        raise HeaderFieldError(
            "record duration %s is negative" % (duration,),
            code="H7_RECORD_DURATION",
            record_duration=str(duration),
        )

    start_datetime = _edf_datetime(startdate, starttime)

    layout = _detect_layout(blob, n_signals)
    if layout is None:
        for index in range(n_signals):
            base = MAIN_HEADER_BYTES + SIGNAL_HEADER_BYTES * index
            per_record = _int_field(
                blob[base + SIGNAL_SAMPLES[0]:base + SIGNAL_SAMPLES[1]],
                "samples_per_record[%d]" % index,
                "H8_SAMPLES_PER_RECORD",
            )
            if per_record < 0:
                raise HeaderFieldError(
                    "samples per record is negative for signal %d" % index,
                    code="H8_SAMPLES_PER_RECORD",
                    signal=index,
                )
        raise HeaderFieldError(
            "header layout is neither signal-major nor field-major",
            code="H8_SAMPLES_PER_RECORD",
        )

    field_major = _field_major_offsets(n_signals) if layout == LAYOUT_FIELD_MAJOR else None
    labels = []
    samples = []
    for index in range(n_signals):
        if field_major is None:
            base = MAIN_HEADER_BYTES + SIGNAL_HEADER_BYTES * index
            label_at = base + SIGNAL_LABEL[0]
            sample_at = base + SIGNAL_SAMPLES[0]
        else:
            label_at = field_major["label"] + SIGNAL_LABEL[1] * index
            sample_at = field_major["samples"] + 8 * index
        labels.append(_text(blob[label_at:label_at + SIGNAL_LABEL[1]]))
        per_record = _int_field(
            blob[sample_at:sample_at + 8],
            "samples_per_record[%d]" % index,
            "H8_SAMPLES_PER_RECORD",
        )
        if per_record < 0:
            raise HeaderFieldError(
                "samples per record is negative for signal %d" % index,
                code="H8_SAMPLES_PER_RECORD",
                signal=index,
            )
        samples.append(per_record)

    annotation_only = (
        duration == 0
        and n_records == 1
        and n_signals == 1
        and labels[0].strip().lower().startswith("edf annotations")
    )
    if duration == 0 and not annotation_only:
        raise HeaderFieldError(
            "record duration 0 is only allowed for a single-record annotation-only file",
            code="H7_RECORD_DURATION",
            record_duration="0",
            n_signals=n_signals,
            n_records=n_records,
        )

    header = EdfHeader(
        role=role,
        format=_format_of(reserved, version),
        version=version,
        n_signals=n_signals,
        header_bytes=declared,
        n_records=n_records,
        record_duration=duration,
        start_decl="%s %s" % (startdate, starttime),
        start_datetime=start_datetime,
        labels=tuple(labels),
        samples_per_record=tuple(samples),
        patient_digest=_digest(blob[PATIENT[0]:PATIENT[1]]),
        recording_digest=_digest(blob[RECORDING[0]:RECORDING[1]]),
        reserved=reserved,
        layout=layout,
    )
    return header


def inspect_source(source, *, role="unknown"):
    """Read exactly one header region from a source and parse it.

    Two reads at most: the 256-byte preamble, then exactly the remainder that
    the preamble declares. The declared length is validated against the ceiling
    before the second read, so a corrupt signal count cannot turn into a large
    read. Nothing at or beyond header_bytes is ever requested.
    """
    size = source.size
    if size < MAIN_HEADER_BYTES:
        raise HeaderReadError(
            "file is %d bytes, below the %d-byte preamble" % (size, MAIN_HEADER_BYTES),
            code="H1_HEADER_SHORT",
            file_size=size,
        )
    preamble = source.read_at(0, MAIN_HEADER_BYTES)
    if len(preamble) != MAIN_HEADER_BYTES:
        raise HeaderReadError(
            "preamble read returned %d of %d bytes" % (len(preamble), MAIN_HEADER_BYTES),
            code="H1_HEADER_SHORT",
            got=len(preamble),
        )
    _n_signals, declared = _preamble_layout(preamble)
    remainder = declared - MAIN_HEADER_BYTES
    rest = source.read_at(MAIN_HEADER_BYTES, remainder) if remainder else b""
    if len(rest) != remainder:
        raise HeaderReadError(
            "signal header is truncated: %d of %d bytes" % (len(rest), remainder),
            code="H1_HEADER_LENGTH",
            got=len(rest),
            expected=remainder,
        )
    blob = preamble + rest
    if len(blob) != declared:
        raise HeaderReadError(
            "header region assembled to %d bytes, expected %d" % (len(blob), declared),
            code="H1_HEADER_LENGTH",
        )
    header = parse_header(blob, role=role)
    expected = header.expected_file_size
    geometry = None if expected is None else (expected == size)
    return HeaderInspection(
        header=header, bytes_read=len(blob), file_size=size, geometry_matches_file_size=geometry
    )


def read_header(path, *, role="unknown", authority=None):
    """Authorized, header-only inspection of one file. Reads exactly header_bytes."""
    (authority or HeaderReadAuthority()).check(path)
    with FileByteSource(path) as source:
        return inspect_source(source, role=role)


# --------------------------------------------------------------------------- #
# Pair comparison (declared headers only)
# --------------------------------------------------------------------------- #


_START_BUCKETS = (
    ("start_equal", 0, 0),
    ("start_lt_30s", 1, 29),
    ("start_30_to_59s", 30, 59),
    ("start_1_to_15min", 60, 899),
    ("start_ge_15min", 900, None),
)


def _bucket(offset):
    if offset is None:
        return "start_unknown"
    magnitude = abs(offset)
    for name, low, high in _START_BUCKETS:
        if magnitude == low and high == low:
            return name
        if magnitude >= low and (high is None or magnitude <= high):
            return name
    return "start_unknown"


@dataclass(frozen=True)
class PairHeaderDelta:
    """One PSG/Hypnogram header comparison. No acceptance field exists."""

    case_digest: str
    start_offset_seconds: Optional[int]
    start_relation: str
    record_duration_equal: Optional[bool]
    n_records_equal: Optional[bool]
    total_duration_equal: Optional[bool]
    format_equal: bool
    patient_digest_equal: bool
    recording_digest_equal: bool
    hyp_single_annotation_channel: bool
    hyp_is_edf_plus: bool

    @property
    def clock_relation(self):
        return DECISION["clock_relation"]

    @property
    def annotation_alignment(self):
        return DECISION["annotation_alignment"]


def compare_pair(psg, hyp, *, case_id=None):
    """Compare two declared headers. Never returns an acceptance verdict.

    'case_id' is hashed before it is stored, so a report cannot leak a path or a
    subject id.
    """
    if psg.start_datetime is None or hyp.start_datetime is None:
        offset = None
        relation = "UNKNOWN"
    else:
        delta = hyp.start_datetime - psg.start_datetime
        offset = int(round(delta.total_seconds()))
        relation = "SAME_DECLARED_START" if offset == 0 else "DIFFERENT_DECLARED_START"

    psg_total = psg.total_duration
    hyp_total = hyp.total_duration
    if psg_total is None or hyp_total is None:
        total_equal = None
    else:
        total_equal = psg_total == hyp_total

    # An annotation-only Hypnogram has one data record and no record grid, so
    # comparing record counts or a record duration to the PSG is not applicable:
    # report None (unknown) instead of False, which would read as a mismatch.
    annotation_only = psg.annotation_only or hyp.annotation_only
    record_duration_equal = (
        None if annotation_only else psg.record_duration == hyp.record_duration
    )
    n_records_equal = (
        None
        if annotation_only or psg.n_records < 0 or hyp.n_records < 0
        else psg.n_records == hyp.n_records
    )

    digest_source = case_id if case_id is not None else psg.patient_digest + hyp.patient_digest
    return PairHeaderDelta(
        case_digest=hashlib.sha256(str(digest_source).encode("utf-8")).hexdigest()[:16],
        start_offset_seconds=offset,
        start_relation=relation,
        record_duration_equal=record_duration_equal,
        n_records_equal=n_records_equal,
        total_duration_equal=total_equal,
        format_equal=psg.format == hyp.format,
        patient_digest_equal=psg.patient_digest == hyp.patient_digest,
        recording_digest_equal=psg.recording_digest == hyp.recording_digest,
        hyp_single_annotation_channel=hyp.single_annotation_channel,
        hyp_is_edf_plus=hyp.is_edf_plus,
    )


def _counts(flags):
    out = {"true": 0, "false": 0, "unknown": 0}
    for flag in flags:
        if flag is None:
            out["unknown"] += 1
        elif flag:
            out["true"] += 1
        else:
            out["false"] += 1
    return out


def aggregate_deltas(
    deltas,
    *,
    header_failures=(),
    bytes_read_total=0,
    max_bytes_read_per_file=0,
):
    """Aggregate counts only. There is deliberately no accept/aligned parameter.

    The output has no paths, no names and no timestamps: only counts per bucket,
    feature tallies, the fixed DECISION block and the interpretation limits.
    """
    if max_bytes_read_per_file > MAX_HEADER_BYTES:
        raise ValueError(
            "reported per-file read %d exceeds the header ceiling %d"
            % (max_bytes_read_per_file, MAX_HEADER_BYTES)
        )
    if bytes_read_total < 0:
        raise ValueError("bytes_read_total must not be negative")
    n = len(deltas)
    buckets = {"start_equal": 0}
    for name, _low, _high in _START_BUCKETS[1:]:
        buckets[name] = 0
    buckets["start_unknown"] = 0
    direction = {"hyp_after_psg": 0, "hyp_before_psg": 0, "same": 0}
    offsets = []
    for delta in deltas:
        buckets[_bucket(delta.start_offset_seconds)] += 1
        if delta.start_offset_seconds is None:
            continue
        offsets.append(delta.start_offset_seconds)
        if delta.start_offset_seconds > 0:
            direction["hyp_after_psg"] += 1
        elif delta.start_offset_seconds < 0:
            direction["hyp_before_psg"] += 1
        else:
            direction["same"] += 1

    failure_codes = {}
    for error in header_failures:
        failure_codes[error.code] = failure_codes.get(error.code, 0) + 1

    digest = hashlib.sha256()
    for case_digest in sorted(delta.case_digest for delta in deltas):
        digest.update(case_digest.encode("ascii"))

    return {
        "schema": "sleep_edf_header_audit_v1",
        "scope": "declared EDF headers only, no data records, no TAL",
        "inputs": {
            "n_cases": n,
            "n_header_failures": len(header_failures),
            "case_digest": digest.hexdigest()[:32],
        },
        "start_offset_buckets": buckets,
        "start_offset_direction": direction,
        "start_offset_seconds_histogram": {
            "n_nonzero": sum(1 for value in offsets if value != 0),
            "n_distinct": len(set(offsets)),
            "min": min(offsets) if offsets else None,
            "max": max(offsets) if offsets else None,
        },
        "feature_tallies": {
            "record_duration_equal": _counts(d.record_duration_equal for d in deltas),
            "n_records_equal": _counts(d.n_records_equal for d in deltas),
            "total_duration_equal": _counts(d.total_duration_equal for d in deltas),
            "format_equal": _counts(d.format_equal for d in deltas),
            "patient_digest_equal": _counts(d.patient_digest_equal for d in deltas),
            "recording_digest_equal": _counts(d.recording_digest_equal for d in deltas),
            "hyp_single_annotation_channel": _counts(
                d.hyp_single_annotation_channel for d in deltas
            ),
            "hyp_is_edf_plus": _counts(d.hyp_is_edf_plus for d in deltas),
        },
        "header_failure_codes": failure_codes,
        "read_budget": {
            "max_header_bytes_per_file": MAX_HEADER_BYTES,
            "bytes_read_total": int(bytes_read_total),
            "max_bytes_read_per_file": int(max_bytes_read_per_file),
        },
        "decision": dict(DECISION),
        "non_inferences": list(NON_INFERENCES),
    }


# --------------------------------------------------------------------------- #
# Synthetic fixture construction (never used on real data)
# --------------------------------------------------------------------------- #


def _pack(text, width):
    raw = text.encode("latin-1")
    if len(raw) > width:
        raise ValueError("text %r does not fit in %d bytes" % (text, width))
    return raw.ljust(width, b" ")


def synthetic_edf_bytes(
    *,
    labels=("EEG Fpz-Cz",),
    n_records=40,
    record_duration="30",
    startdate="01.01.87",
    starttime="22.30.00",
    reserved="EDF+C",
    version="0",
    patient="X X X X",
    recording="Startdate 01-JAN-1987 X X X",
    samples_per_record=None,
    payload_bytes=64,
    payload_byte=0,
    header_bytes_override=None,
    n_signals_override=None,
    layout="signal_major",
):
    """Build a synthetic EDF/EDF+ byte string with a fake data region.

    The payload exists only so that a reader which over-reads becomes visible in
    a spy source; its content is never parsed. Overrides let tests build headers
    whose declared fields disagree with each other.
    """
    labels = tuple(labels)
    n_signals = n_signals_override if n_signals_override is not None else len(labels)
    if samples_per_record is None:
        samples = [256] * n_signals
    else:
        samples = list(samples_per_record)
        if len(samples) != n_signals:
            raise ValueError("samples_per_record must match the signal count")
    if layout not in ("signal_major", "field_major"):
        raise ValueError("layout must be 'signal_major' or 'field_major'")
    if header_bytes_override is not None:
        declared = header_bytes_override
    else:
        declared = MAIN_HEADER_BYTES + SIGNAL_HEADER_BYTES * n_signals
    buf = bytearray(MAIN_HEADER_BYTES + SIGNAL_HEADER_BYTES * n_signals)
    buf[VERSION[0]:VERSION[1]] = _pack(version, 8)
    buf[PATIENT[0]:PATIENT[1]] = _pack(patient, 80)
    buf[RECORDING[0]:RECORDING[1]] = _pack(recording, 80)
    buf[STARTDATE[0]:STARTDATE[1]] = _pack(startdate, 8)
    buf[STARTTIME[0]:STARTTIME[1]] = _pack(starttime, 8)
    buf[HEADER_BYTES_FIELD[0]:HEADER_BYTES_FIELD[1]] = _pack(str(declared), 8)
    buf[RESERVED[0]:RESERVED[1]] = _pack(reserved, RESERVED[1] - RESERVED[0])
    buf[N_RECORDS[0]:N_RECORDS[1]] = _pack(str(n_records), 8)
    buf[RECORD_DURATION[0]:RECORD_DURATION[1]] = _pack(record_duration, 8)
    buf[N_SIGNALS[0]:N_SIGNALS[1]] = _pack(str(n_signals), 4)
    blocks = []
    for index in range(n_signals):
        label = labels[index] if index < len(labels) else "EEG synthetic"
        block = bytearray(SIGNAL_HEADER_BYTES)
        block[SIGNAL_LABEL[0]:SIGNAL_LABEL[1]] = _pack(label, 16)
        block[16:96] = _pack("synthetic transducer", 80)
        block[96:104] = _pack("uV", 8)
        block[104:112] = _pack("-500", 8)
        block[112:120] = _pack("500", 8)
        block[120:128] = _pack("-32768", 8)
        block[128:136] = _pack("32767", 8)
        block[136:216] = _pack("HP:0.1Hz LP:75Hz", 80)
        block[SIGNAL_SAMPLES[0]:SIGNAL_SAMPLES[1]] = _pack(str(samples[index]), 8)
        blocks.append(block)
    if layout == "signal_major":
        for index, block in enumerate(blocks):
            base = MAIN_HEADER_BYTES + SIGNAL_HEADER_BYTES * index
            buf[base:base + SIGNAL_HEADER_BYTES] = block
    else:
        offsets = _field_major_offsets(n_signals)
        for index, block in enumerate(blocks):
            for name, width in _FIELD_MAJOR_WIDTHS:
                source = _SIGNAL_FIELD_OFFSETS[name]
                target = offsets[name] + width * index
                buf[target:target + width] = block[source:source + width]
    payload = bytes([payload_byte]) * max(0, int(payload_bytes))
    return bytes(buf) + payload


# --------------------------------------------------------------------------- #
# CLI (refuses real data unless explicitly authorized)
# --------------------------------------------------------------------------- #


def _self_test_pairs(directory):
    """Build two synthetic pairs in a temp directory and aggregate them."""
    cases = []
    for index, hyp_offset_seconds in enumerate((0, 30)):
        psg_name = os.path.join(directory, "pair%02d-PSG.edf" % index)
        hyp_name = os.path.join(directory, "pair%02d-Hypnogram.edf" % index)
        psg_dt = datetime.datetime(1987, 1, 1, 22, 30, 0) + datetime.timedelta(hours=index)
        hyp_dt = psg_dt + datetime.timedelta(seconds=hyp_offset_seconds)
        with open(psg_name, "wb") as handle:
            handle.write(
                synthetic_edf_bytes(
                    labels=("EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"),
                    n_records=40,
                    startdate=psg_dt.strftime("%d.%m.%y"),
                    starttime=psg_dt.strftime("%H.%M.%S"),
                    reserved="",
                    payload_bytes=32,
                )
            )
        with open(hyp_name, "wb") as handle:
            handle.write(
                synthetic_edf_bytes(
                    labels=("EDF Annotations",),
                    n_records=40,
                    startdate=hyp_dt.strftime("%d.%m.%y"),
                    starttime=hyp_dt.strftime("%H.%M.%S"),
                    payload_bytes=32,
                )
            )
        cases.append((psg_name, hyp_name))
    authority = HeaderReadAuthority(real_data_authorized=False, authorized_roots=(directory,))
    deltas = []
    total_bytes = 0
    peak = 0
    for psg_name, hyp_name in cases:
        psg = read_header(psg_name, role="psg", authority=authority)
        hyp = read_header(hyp_name, role="hypnogram", authority=authority)
        total_bytes += psg.bytes_read + hyp.bytes_read
        peak = max(peak, psg.bytes_read, hyp.bytes_read)
        deltas.append(compare_pair(psg.header, hyp.header, case_id=os.path.basename(psg_name)))
    return aggregate_deltas(deltas, bytes_read_total=total_bytes, max_bytes_read_per_file=peak)


def main(argv=None):
    """Entry point. With no explicit authorization, only --self-test may run."""
    import argparse
    import tempfile

    parser = argparse.ArgumentParser(
        description="Sleep-EDF SC header-only audit (aggregate only; no data records, no TAL)"
    )
    parser.add_argument("--self-test", action="store_true", help="synthetic pairs in a temp dir")
    parser.add_argument("--pairs", help="JSON list of {case_id, psg, hypnogram}; needs authorization")
    parser.add_argument("--authorize-root", action="append", default=[], help="allowed root")
    parser.add_argument(
        "--real-data-authorized",
        action="store_true",
        help="assert that a real header read was authorized for these roots",
    )
    parser.add_argument("--json-out", help="write the aggregate JSON here instead of stdout")
    args = parser.parse_args(argv)

    if args.self_test:
        with tempfile.TemporaryDirectory() as directory:
            report = _self_test_pairs(directory)
        text = json.dumps(report, indent=2, sort_keys=True)
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as handle:
                handle.write(text + "\n")
        print(text)
        return 0

    if not args.pairs:
        print(
            "refusing to run: no real-run authorization is active and no --self-test was "
            "requested. Real header reads require --pairs, --authorize-root and "
            "--real-data-authorized.",
            file=sys.stderr,
        )
        return 2
    if not args.authorize_root:
        print("refusing to run: --pairs needs at least one --authorize-root", file=sys.stderr)
        return 2
    if not args.real_data_authorized:
        print(
            "refusing to run: reading a real PSG or Hypnogram header needs "
            "--real-data-authorized plus a documented authorization record",
            file=sys.stderr,
        )
        return 2

    with open(args.pairs, "r", encoding="utf-8") as handle:
        pairs = json.load(handle)
    if not isinstance(pairs, list) or not pairs:
        print("refusing to run: --pairs must be a non-empty JSON list", file=sys.stderr)
        return 2
    for item in pairs:
        if not isinstance(item, dict) or "psg" not in item or "hypnogram" not in item:
            print(
                "refusing to run: every entry needs psg and hypnogram keys",
                file=sys.stderr,
            )
            return 2
    authority = HeaderReadAuthority(
        real_data_authorized=True, authorized_roots=tuple(args.authorize_root)
    )
    deltas = []
    failures = []
    total_bytes = 0
    peak = 0
    for item in pairs:
        try:
            psg = read_header(item["psg"], role="psg", authority=authority)
            hyp = read_header(item["hypnogram"], role="hypnogram", authority=authority)
        except HeaderAuditError as error:
            failures.append(error)
            continue
        total_bytes += psg.bytes_read + hyp.bytes_read
        peak = max(peak, psg.bytes_read, hyp.bytes_read)
        deltas.append(compare_pair(psg.header, hyp.header, case_id=item.get("case_id")))
    report = aggregate_deltas(
        deltas,
        header_failures=failures,
        bytes_read_total=total_bytes,
        max_bytes_read_per_file=peak,
    )
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
