"""Replay the original HMC input pack without importing unrelated feature models."""
import ast
from fractions import Fraction
import hashlib
from math import gcd
from pathlib import Path
import re
import sys
from types import ModuleType

import numpy as np
from scipy.signal import resample_poly

from scripts import sleep_edf_header_audit as edf
from scripts import sit_bspc_round2_hmc_fit as fit


MODULE = 'scripts.sit_jbhi_two_timescale_intake'
PIN = '5a627e2479bcbece5dc66e5cd69fe7267a635ff25b3870742d53d96bf5611547'
DEFINITIONS = {'TechnicalExclusion', 'admit', 'read_edf', 'wave_grid'}


def load_waveform_methods():
    path = Path(__file__).with_name(MODULE.rsplit('.', 1)[1]+'.py')
    raw = path.read_bytes()
    fit.require(hashlib.sha256(raw).hexdigest() == PIN, 'exact archived waveform/QC source')
    tree = ast.parse(raw, filename=str(path))
    definitions = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in DEFINITIONS]
    fit.require({n.name for n in definitions} == DEFINITIONS and len(definitions) == len(DEFINITIONS),
                'only the fixed EDF parser and waveform admission functions')
    module = ModuleType(MODULE)
    module.__file__ = str(path)
    module.__dict__.update(edf=edf, require=fit.require, re=re, np=np, Fraction=Fraction,
                           hashlib=hashlib, gcd=gcd, resample_poly=resample_poly)
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), module.__dict__)
    return module


if __name__ == '__main__':
    fit.require(len(sys.argv) > 1 and sys.argv[1] == 'prepare', 'portable entry is for HMC source preparation only')
    sys.modules[MODULE] = load_waveform_methods()
    fit.main()
