"""Separate nominal schedule opportunity from realized delivery for N2 destination alerts.

What the two opportunity definitions are
========================================
The frozen S7 replay toolkit scores a *realized* trace: it can only report entries that
the deployed pipeline actually delivered. A reviewer cannot tell from those counts
whether a missing alert was lost because the schedule never offered a slot, or because
the deployed call, its receipt, or the issued label was missing. This module keeps the
two quantities apart on the same N2 destination rule and the same grid.

``Q_sched`` -- nominal schedule opportunity. An opportunity is offered by the
independently specified call plan itself: the planned call exists for a planned cutoff whose
segment is EEG-supported and reference-scored, and the *pre-fixed* design delay (0 ms
by default) would place the alert inside ``(entry, entry + deadline]`` and strictly
before the documented exit. The issued label values and any gate play no part, so
``Q_sched`` cannot shrink because a detector stayed silent.

``Q_sys`` -- realized opportunity. Same window and same entry, but timed with the
receipts the deployed pipeline actually produced. An edge is realized only when *both*
of its planned calls produced a valid output (a label and a receipt). No edge is
created across a missing output or across a support seam. The predicted class and any
gate still play no part, so ``Q_sys`` isolates delivery loss from decision loss.

``P``, ``m`` and ``unmatched`` are the decision-side counts of the realized trace: the
alerts whose destination label is N2, the distinct entries confirmed by one of them,
and the remainder. ``Q_sys - m`` therefore counts delivery-realized opportunities that
the issued labels did not convert into a confirmed alert.

Reference convention (identical to S7)
=====================================
Row ``i`` describes the call for the interval immediately before its cutoff, so the
30-s reference epoch of that interval starts at ``cutoff - hop`` in the annotated
30-s grid, where ``hop`` is 15,000 ms for the fine stream and 30,000 ms for the coarse
stream. Both 15-s halves of one 30-s epoch carry that epoch's label; cutoffs that are
multiples of 30,000 ms close their epoch, cutoffs that are odd multiples of 15,000 ms
open one. Names: ``b`` entry onset, ``d`` documented end (exclusive), ``e`` cutoff of
the newest call of an edge, ``a`` arrival.

The fixed inequalities are the ones the clinical scorer uses, with an edge arrival
taken as the later of its two endpoint receipts::

    timely(a, b, d)  <=>  b < a <= b + deadline  and  a < d

so the deadline is inclusive and the documented end is exclusive. Write ``e`` for the
cutoff of the newest call of an edge, so the two clocks are ``a = e`` for the schedule
(null delay) and ``a = max(receipt[i-1], receipt[i])`` for the delivery. Every planned
edge of an entry lies inside that entry's epoch, hence ``e > b`` holds structurally and
needs no separate test.

Input construction
==================
One CSV per already aligned recording, header
``cutoff_ms,received_ms,reference,prediction[,eeg_supported]``:

* ``cutoff_ms`` -- right endpoint of the planned EEG input window; a positive,
  strictly increasing multiple of 15,000 ms. Every planned cutoff keeps a row, even
  when the pipeline issued nothing.
* ``received_ms`` -- time the consumer received the call, at or after its cutoff, and
  non-decreasing over the rows that have one. Leave it empty when no valid output was
  received, and leave ``prediction`` empty on exactly those rows.
* ``reference`` -- label (0..4) of the 30-s reference epoch containing the interval
  before the cutoff; repeat it for the second 15-s half. Leave it empty where the
  segment is not reference-scored; that is a support break, not a label 0.
* ``prediction`` -- the label any causal stager issued, 0..4. Only its presence and
  its destination decide ``P``; it never enters ``Q_sched`` or ``Q_sys``.
* ``eeg_supported`` -- optional 0/1 flag for input-side readiness. When the column is
  absent every reference-scored row is treated as EEG-supported, which is what the
  legacy S7 fixtures express by omitting rows.

Scored blocks are the maximal runs of adjacent supported planned calls. Comparability
with the coarse stream requires each block to begin and end at cutoffs shared with the
30-s stream, i.e. multiples of 30,000 ms, and requires both 15-s halves of an epoch to
agree on their label. A gap is expressed by leaving ``reference`` empty for every
planned call strictly inside the gap while the calls on its two edges remain scored:
the calls at 60,000 and 180,000 ms stay supported, 75,000 through 165,000 ms go empty.
Misaligned input is refused instead of repaired, see ``ValueError`` below. A recording
whose two cadences would not share reference entries and scored exposure is refused
too, because ``R`` and ``H`` would then not be comparable.

How to run
==========
::

    python -B schedule_audit.py example_missing_outputs.csv --deadline-ms 60000
    python -B schedule_audit.py examples/two_entries.csv --deadline-ms 60000 60024
    python -B schedule_audit.py trace.csv --deadline-ms 60000 --out report.json
    python -B -m unittest test_schedule_audit -v

``example_missing_outputs.csv`` carries the same shape as the S7 fixture and leaves the
calls at 60,000 and 165,000 ms without an output. At 60,000 ms the fine cadence still
reports two reference entries, two nominal opportunities and 0.05 scored edge-hours, but
only one realized opportunity: the entry entering at 30,000 ms keeps its slot, while the
entry entering at 150,000 ms loses it because the only timely call, the one at 165,000
ms, produced nothing. The coarse cadence offers one slot, and that slot is the call at
60,000 ms which itself produced no output, so ``Q_sched`` remains 1 while ``Q_sys`` is 0.

The JSON report gives, per deadline and cadence, the planned reference entries ``R``,
the planned exposure ``H`` in hours, ``Q_sched``, ``Q_sys``, ``P``, ``m``, ``unmatched``,
the planned/delivered/missing edge counts, the missing-output counters, the entry
ledger and the strata that separate schedule-only from delivery-only opportunities.
``opportunity_strata`` summarizes the fine cadence, ``cadence_strata`` compares the two
cadences entry by entry. Undefined rates are ``null``. The report also carries the input
and module SHA-256 so a run can be frozen; the fingerprint of the report file itself is
the SHA-256 of that file. This software is for offline research evaluation of an audit
design, not an online stager, a controller or a medical device.

Conformance with the frozen S7 report
=====================================
``examples/two_entries.csv`` of the released S7 toolkit is read unchanged (its SHA-256
is 09cb7c81b6cbb3d08994f1c84994d04bc3449a39109c5576e625134c41968e82) and yields the
published counts at both deadlines: two reference entries and four minutes of scored
edge exposure per cadence; eligible 2 and 1, sent 3 and 1, confirmed 2 and 0 - then 2
and 1 at 60,024 ms; one unmatched alert on the 15-s stream; entry windows 30,000-60,000
and 90,000-180,000 ms with receipts 45,010, 135,010 and 150,024 ms. ``test_schedule_audit``
pins those numbers and the fixture fingerprint. The one deliberate difference is that
``R`` and ``H`` here are derived from the plan, readiness and references only, so they
survive a missing output; the S7 input contract cannot express a missing output, and
its realized scorer needs both calls of an edge to be valid. On complete traces the two
definitions therefore coincide, and on incomplete ones this audit keeps the schedule
side intact, which is the separation the audit exists to report.

Why a nonzero design delay is refused
=====================================
With a zero design delay the nominal arrival of an edge equals its cutoff. Because
every receipt is at or after its cutoff, a delivery-realized opportunity is always also
a nominal one, so ``Q_sys`` nests inside ``Q_sched`` and the difference is attributable
to delivery. For a nonzero design delay both the nominal and the realized arrival are
shifted inside a bounded window: an edge can then be nominal-eligible while its realized
arrival falls past the deadline or past ``d``, and the entry a shifted arrival belongs
to can differ from the entry of its cutoff. ``Q_sys`` would no longer nest, and the
reported difference could not be read as delivery loss. Only 0 ms is accepted, as the
nominal upper bound.

Source and limits
=================
This is an independent, standard-library-only implementation of the audit described in
the revision protocol. It reads the legacy four-column S7 fixture unchanged and
reproduces that fixture's published entry, eligible, sent and confirmed counts, but it
does not import, modify or replace the frozen S7/S6 software or their reported results,
and it neither derives support from raw EEG nor resamples gaps. It makes no clinical
claim and releases no participant data.
"""

import argparse
import bisect
import csv
import json
import platform
import sys
from hashlib import sha256
from pathlib import Path

FINE_MS = 15_000
COARSE_MS = 30_000
EPOCH_MS = 30_000
CADENCES = (('15', FINE_MS), ('30', COARSE_MS))
N2 = 2
STAGES = 5
LIMIT = 10 ** 12
HOUR_MS = 3_600_000
FIELDS = ('cutoff_ms', 'received_ms', 'reference', 'prediction')
FLAG = 'eeg_supported'
ACCEPTED_HEADERS = (FIELDS, FIELDS + (FLAG,))


class Row(object):
    """One planned call with optional output, reference coverage and readiness."""

    __slots__ = ('line', 'cutoff', 'received', 'reference', 'prediction', 'eeg')

    def __init__(self, line, cutoff, received, reference, prediction, eeg):
        self.line = line
        self.cutoff = cutoff
        self.received = received
        self.reference = reference
        self.prediction = prediction
        self.eeg = eeg

    @property
    def supported(self):
        """Whether the segment is EEG-supported and reference-scored."""
        return self.eeg and self.reference is not None

    @property
    def issued(self):
        """Whether a valid output reached the consumer."""
        return self.prediction is not None and self.received is not None


class Run(object):
    """Maximal same-label run of supported calls inside one scored block."""

    __slots__ = ('label', 'onset', 'end', 'opening', 'closing', 'entry')

    def __init__(self, label, onset, end, opening, closing):
        self.label = label
        self.onset = onset
        self.end = end
        self.opening = opening
        self.closing = closing
        self.entry = None


class Plan(object):
    """Scored blocks, reference runs and planned exposure of one cadence."""

    def __init__(self, hop, blocks, runs):
        self.hop = hop
        self.blocks = blocks
        self.runs = runs
        self.spans = [(run.onset, run.end, run.entry) for run in runs]
        self.starts = [run.onset for run in runs]
        self.entries = [run for run in runs if run.entry is not None]
        self.planned_edges = sum(len(block) - 1 for block in blocks)
        self.exposure_ms = self.planned_edges * hop

    def locate(self, instant):
        """Return (entry index, onset, end) of the run containing ``instant``."""
        position = bisect.bisect_right(self.starts, instant) - 1
        if position < 0:
            return None
        onset, end, entry = self.spans[position]
        if instant >= end:
            return None
        return entry, onset, end


def epoch_onset(cutoff, hop):
    """Start of the 30-s reference epoch containing the interval before ``cutoff``."""
    return ((cutoff - hop) // EPOCH_MS) * EPOCH_MS


def timely(arrival, onset, end, deadline_ms):
    """Fixed N2 window: strictly after entry, inclusive deadline, strictly before exit."""
    return onset < arrival <= onset + deadline_ms and arrival < end


def integer(text, name, line):
    """Parse one optional integer cell."""
    label = text.strip()
    if not label:
        return None
    try:
        value = int(label)
    except ValueError:
        raise ValueError('Line {0}: {1} must be an integer or empty'.format(line, name))
    if abs(value) >= LIMIT:
        raise ValueError('Line {0}: {1} is outside the supported integer range'.format(line, name))
    return value


def flag(text, line):
    """Parse the optional readiness flag."""
    label = text.strip()
    if label not in ('0', '1'):
        raise ValueError('Line {0}: eeg_supported must be 0 or 1'.format(line))
    return label == '1'


def load(path):
    """Read one planned call trace, refusing anything the audit cannot align."""
    with Path(path).open(encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source)
        names = tuple(reader.fieldnames or ())
        if names not in ACCEPTED_HEADERS:
            raise ValueError('Use the header {0}, optionally with a trailing {1} column'.format(
                ','.join(FIELDS), FLAG))
        flagged = FLAG in names
        rows = []
        for record in reader:
            line = reader.line_num
            if None in record:
                raise ValueError('Line {0}: too many fields'.format(line))
            cutoff = integer(record['cutoff_ms'], 'cutoff_ms', line)
            received = integer(record['received_ms'], 'received_ms', line)
            reference = integer(record['reference'], 'reference', line)
            prediction = integer(record['prediction'], 'prediction', line)
            ready = flag(record[FLAG], line) if flagged else True
            if cutoff is None:
                raise ValueError('Line {0}: cutoff_ms is required for every planned call'.format(line))
            if cutoff <= 0 or cutoff % FINE_MS:
                raise ValueError('Line {0}: cutoff_ms must be a positive multiple of {1}'.format(line, FINE_MS))
            if reference is not None and not 0 <= reference < STAGES:
                raise ValueError('Line {0}: reference must be 0..4 or empty'.format(line))
            if prediction is not None and not 0 <= prediction < STAGES:
                raise ValueError('Line {0}: prediction must be 0..4 or empty'.format(line))
            if (received is None) != (prediction is None):
                raise ValueError('Line {0}: provide both received_ms and prediction, or leave both '
                                 'empty when no valid output was received'.format(line))
            if received is not None and received < cutoff:
                raise ValueError('Line {0}: received_ms must be at or after cutoff_ms'.format(line))
            rows.append(Row(line, cutoff, received, reference, prediction, ready))
    if len(rows) < 2:
        raise ValueError('At least two planned calls are needed')
    for before, after in zip(rows, rows[1:]):
        if after.cutoff <= before.cutoff:
            raise ValueError('Line {0}: cutoff_ms must increase'.format(after.line))
    previous_receipt = None
    for row in rows:
        if row.received is not None:
            if previous_receipt is not None and row.received < previous_receipt:
                raise ValueError('Line {0}: received_ms must not decrease across rows with outputs'.format(row.line))
            previous_receipt = row.received
    return rows


def plan(rows, hop):
    """Derive scored blocks and reference runs from the plan, readiness and references."""
    blocks = []
    for index, row in enumerate(rows):
        if not row.supported or row.cutoff % hop:
            continue
        if blocks and rows[blocks[-1][-1]].cutoff + hop == row.cutoff:
            blocks[-1].append(index)
        else:
            blocks.append([index])
    if not blocks:
        raise ValueError('No planned call is both EEG-supported and reference-scored')
    for block in blocks:
        opening, closing = rows[block[0]].cutoff, rows[block[-1]].cutoff
        if opening % EPOCH_MS or closing % EPOCH_MS:
            raise ValueError(
                'A scored block runs from {0} to {1} ms, but every scored block must begin and end at '
                'a cutoff shared with the 30-s stream (a multiple of {2} ms), so that reference entries '
                'and scored exposure stay comparable across cadences. Express a support gap by leaving '
                'reference empty for every planned call strictly inside the gap while the calls at its '
                'two edges, both multiples of {2} ms, remain scored.'.format(opening, closing, EPOCH_MS))
        for left, right in zip(block, block[1:]):
            if rows[left].cutoff % EPOCH_MS and rows[left].reference != rows[right].reference:
                raise ValueError(
                    'Line {0}: the two 15-s halves at {1} and {2} ms belong to one 30-s reference epoch '
                    'and must carry the same label'.format(rows[right].line, rows[left].cutoff, rows[right].cutoff))
    runs = []
    tally = 0
    for block in blocks:
        begin = 0
        for offset in range(1, len(block) + 1):
            if offset < len(block) and rows[block[offset]].reference == rows[block[begin]].reference:
                continue
            first, last = block[begin], block[offset - 1]
            runs.append(Run(rows[first].reference, epoch_onset(rows[first].cutoff, hop), rows[last].cutoff,
                            begin > 0, offset < len(block)))
            begin = offset
            if runs[-1].label == N2 and runs[-1].opening:
                runs[-1].entry = tally
                tally += 1
    for run in runs:
        if run.entry is None:
            continue
        length = run.end - run.onset
        if length <= 0 or length % EPOCH_MS:
            raise ValueError(
                'The N2 reference run entering at {0} ms and documented to {1} ms does not lie on the '
                '30-s epoch grid; check that every scored block stays aligned to shared cutoffs'.format(
                    run.onset, run.end))
    return Plan(hop, blocks, runs)


def audit(rows, scheme, deadline_ms):
    """Count planned opportunity, realized opportunity and decision outcomes."""
    scheduled = {}
    delivered = {}
    alerted = {}
    matched = {}
    alerts = 0
    delivered_edges = 0
    for block in scheme.blocks:
        for left, right in zip(block, block[1:]):
            cutoff = rows[right].cutoff
            issues = rows[left].issued and rows[right].issued
            candidate = issues and rows[left].prediction != N2 and rows[right].prediction == N2
            if issues:
                delivered_edges += 1
            if candidate:
                alerts += 1
            target = scheme.locate(epoch_onset(cutoff, scheme.hop))
            if target is None or target[0] is None:
                continue
            index, onset, end = target
            if timely(cutoff, onset, end, deadline_ms) and index not in scheduled:
                scheduled[index] = (cutoff, None)
            if not issues:
                continue
            receipt = max(rows[left].received, rows[right].received)
            if timely(receipt, onset, end, deadline_ms) and index not in delivered:
                delivered[index] = (cutoff, receipt)
            if candidate and timely(receipt, onset, end, deadline_ms) and index not in matched:
                alerted[index] = (cutoff, receipt)
                matched[index] = receipt
    reference = len(scheme.entries)
    schedule_count = len(scheduled)
    delivery_count = len(delivered)
    confirmed = len(matched)
    if not 0 <= confirmed <= delivery_count <= schedule_count <= reference:
        raise RuntimeError('Opportunity counts are not nested: {0} {1} {2} {3}'.format(
            confirmed, delivery_count, schedule_count, reference))
    if confirmed > alerts:
        raise RuntimeError('More confirmed entries than alerts')
    ledger = []
    for run in scheme.entries:
        index = run.entry
        scheduled_call = scheduled.get(index)
        delivered_call = delivered.get(index)
        alert_call = alerted.get(index)
        receipt = matched.get(index)
        ledger.append({
            'entry_ms': run.onset,
            'documented_end_ms': run.end,
            'exit_observed': run.closing,
            'scheduled': scheduled_call is not None,
            'delivered': delivered_call is not None,
            'alerted': alert_call is not None,
            'confirmed': receipt is not None,
            'scheduled_cutoff_ms': scheduled_call[0] if scheduled_call else None,
            'delivered_cutoff_ms': delivered_call[0] if delivered_call else None,
            'delivered_receipt_ms': delivered_call[1] if delivered_call else None,
            'alert_cutoff_ms': alert_call[0] if alert_call else None,
            'alert_receipt_ms': alert_call[1] if alert_call else None,
            'documented_remaining_ms': run.end - receipt if receipt is not None else None,
        })
    hours = scheme.exposure_ms / float(HOUR_MS)
    return {
        'reference_entries': reference,
        'schedule_opportunities': schedule_count,
        'delivery_opportunities': delivery_count,
        'alerts': alerts,
        'confirmed': confirmed,
        'unmatched': alerts - confirmed,
        'schedule_only': schedule_count - delivery_count,
        'delivered_without_alert': delivery_count - confirmed,
        'schedule_without_alert': schedule_count - confirmed,
        'censored_entries': sum(1 for run in scheme.entries if not run.closing),
        'planned_edges': scheme.planned_edges,
        'delivered_edges': delivered_edges,
        'undelivered_edges': scheme.planned_edges - delivered_edges,
        'scored_edge_hours': hours,
        'ledger': ledger,
    }


def percent(numerator, denominator):
    """Percent with an explicit null for a zero denominator."""
    if not denominator:
        return None
    return 100.0 * numerator / denominator


def per_hour(numerator, hours):
    """Rate per scored edge-hour with an explicit null for zero exposure."""
    if not hours:
        return None
    return numerator / hours


def rates(audit_result):
    """Derived rates; every zero denominator becomes null instead of an error."""
    hours = audit_result['scored_edge_hours']
    reference = audit_result['reference_entries']
    return {
        'schedule_opportunity_pct': percent(audit_result['schedule_opportunities'], reference),
        'delivery_opportunity_pct': percent(audit_result['delivery_opportunities'], reference),
        'conditional_recall_pct': percent(audit_result['confirmed'], audit_result['delivery_opportunities']),
        'confirmed_recall_pct': percent(audit_result['confirmed'], reference),
        'precision_pct': percent(audit_result['confirmed'], audit_result['alerts']),
        'alerts_per_hour': per_hour(audit_result['alerts'], hours),
        'unmatched_per_hour': per_hour(audit_result['unmatched'], hours),
    }


def inventory(rows, scheme):
    """Counters that show what the plan lost before any label was compared."""
    return {
        'planned_rows': len(rows),
        'supported_rows': sum(1 for row in rows if row.supported),
        'unscored_rows': sum(1 for row in rows if not row.supported),
        'eeg_unsupported_rows': sum(1 for row in rows if not row.eeg),
        'reference_missing_rows': sum(1 for row in rows if row.reference is None),
        'output_missing_rows': sum(1 for row in rows if not row.issued),
        'scored_blocks_15s': len(scheme.blocks),
    }


def fingerprint(path):
    """SHA-256 of a file, used to freeze the input and the software."""
    return sha256(Path(path).read_bytes()).hexdigest()


def evaluate(path, deadlines_ms=(60_000,), delay_ms=0):
    """Audit one planned trace at each deadline on both cadences."""
    if not isinstance(delay_ms, int) or delay_ms != 0:
        raise ValueError(
            'Only a zero pre-fixed design delay is supported. A positive design delay shifts the nominal '
            'and the realized arrival inside one bounded window, so an edge can be nominal-eligible while '
            'its realized arrival passes the deadline or the documented end, and the entry a shifted '
            'arrival belongs to can differ. Q_sys would then not nest inside Q_sched and the reported '
            'difference could not be read as delivery loss.')
    if not deadlines_ms:
        raise ValueError('Provide at least one deadline in milliseconds')
    if len(set(deadlines_ms)) != len(deadlines_ms):
        raise ValueError('Do not repeat a deadline')
    if any(not isinstance(item, int) or not 0 < item <= LIMIT for item in deadlines_ms):
        raise ValueError('Deadlines must be positive integers in milliseconds')
    rows = load(path)
    schemes = {name: plan(rows, hop) for name, hop in CADENCES}
    fine, coarse = schemes['15'], schemes['30']
    same = len(fine.entries) == len(coarse.entries) and all(
        (a.onset, a.end, a.closing) == (b.onset, b.end, b.closing) for a, b in zip(fine.entries, coarse.entries))
    if not same or fine.exposure_ms != coarse.exposure_ms:
        raise ValueError(
            'The 15-s and 30-s grids do not share reference entries and scored exposure ({0} vs {1} ms of '
            'planned edge exposure), so R and H would not be comparable. A support gap must remove every '
            'planned call strictly inside it, including the calls at multiples of {2} ms, and both of its '
            'edges must stay at multiples of {2} ms.'.format(fine.exposure_ms, coarse.exposure_ms, COARSE_MS))
    report = {
        'format_version': 1,
        'mode': 'nominal schedule opportunity versus realized delivery; N2 destination only; '
                'not an online stager and not a medical device',
        'software': {'module': 'schedule_audit.py', 'module_sha256': fingerprint(__file__),
                     'python': platform.python_version()},
        'trace_sha256': fingerprint(path),
        'reference_convention': 'reference epoch onset = cutoff - hop; both 15-s halves carry the label of '
                                'their 30-s epoch; a cutoff at a multiple of 30000 ms closes its epoch',
        'design_delay_ms': delay_ms,
        'design_delay_note': 'At a zero design delay the nominal arrival of an edge is its cutoff and every '
                             'receipt is at or after its cutoff, so realized opportunities nest inside '
                             'nominal ones.',
        'input': inventory(rows, fine),
        'deadlines_ms': {},
    }
    for deadline in deadlines_ms:
        tier = {}
        results = {}
        for name, _ in CADENCES:
            outcome = audit(rows, schemes[name], deadline)
            results[name] = outcome
            tier[name] = {'counts': {key: value for key, value in outcome.items()
                                     if key != 'ledger' and not key.startswith('_')},
                          'rates': rates(outcome),
                          'entries': outcome['ledger']}
        strata = {'both': 0, 'schedule_only': 0, 'delivery_only': 0, 'neither': 0}
        for fine_entry, coarse_entry in zip(results['15']['ledger'], results['30']['ledger']):
            for key in ('entry_ms', 'documented_end_ms', 'exit_observed'):
                if fine_entry[key] != coarse_entry[key]:
                    raise RuntimeError('Reference entries disagree across cadences')
        for entry in results['15']['ledger']:
            if entry['scheduled'] and entry['delivered']:
                strata['both'] += 1
            elif entry['scheduled']:
                strata['schedule_only'] += 1
            elif entry['delivered']:
                strata['delivery_only'] += 1
            else:
                strata['neither'] += 1
        if strata['delivery_only']:
            raise RuntimeError('A realized opportunity is missing from the nominal schedule at zero delay')
        tier['opportunity_strata'] = strata
        paired = {}
        for flag in ('scheduled', 'delivered'):
            counted = {'both': 0, 'only_15s': 0, 'only_30s': 0, 'neither': 0}
            for fine_entry, coarse_entry in zip(results['15']['ledger'], results['30']['ledger']):
                fine_flag, coarse_flag = fine_entry[flag], coarse_entry[flag]
                if fine_flag and coarse_flag:
                    counted['both'] += 1
                elif fine_flag:
                    counted['only_15s'] += 1
                elif coarse_flag:
                    counted['only_30s'] += 1
                else:
                    counted['neither'] += 1
            paired[flag] = counted
        tier['cadence_strata'] = paired
        tier['shared'] = {'reference_entries': len(fine.entries),
                          'scored_edge_hours': fine.exposure_ms / float(HOUR_MS),
                          'planned_edges_15s': fine.planned_edges,
                          'planned_edges_30s': coarse.planned_edges}
        report['deadlines_ms'][str(deadline)] = tier
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description='Audit nominal schedule opportunity versus realized '
                                                 'delivery for N2 destination alerts.')
    parser.add_argument('trace', type=Path, help='One recording CSV with planned cutoffs and optional outputs')
    parser.add_argument('--deadline-ms', type=int, nargs='+', default=[60_000],
                        help='Reporting deadlines in milliseconds (default: 60000)')
    parser.add_argument('--design-delay-ms', type=int, default=0,
                        help='Pre-fixed design delay; only 0 is accepted (default: 0)')
    parser.add_argument('--out', type=Path, help='Write JSON to a new file instead of stdout')
    args = parser.parse_args(argv)
    try:
        report = evaluate(args.trace, args.deadline_ms, args.design_delay_ms)
        text = json.dumps(report, allow_nan=False, indent=2)
        if args.out:
            with args.out.open('x', encoding='utf-8', newline='\n') as destination:
                destination.write(text + '\n')
        else:
            sys.stdout.write(text + '\n')
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
