"""Portable locations for data, runs, and vendored third-party code."""
from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    env = os.environ.get('SFR_ROOT')
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[1]


def data_root() -> Path:
    env = os.environ.get('SFR_DATA_ROOT') or os.environ.get('RECFNO_DATA_ROOT')
    if env:
        return Path(env).expanduser().resolve()
    return repo_root() / 'data'


def runs_root() -> Path:
    env = os.environ.get('SFR_RUNS_ROOT')
    if env:
        return Path(env).expanduser().resolve()
    return repo_root() / 'notes' / 'runs'


def recfno_root() -> Path:
    return repo_root() / 'third_party' / 'recfno'


def fundps_root() -> Path:
    env = os.environ.get('SFR_FUNDPS_ROOT')
    if env:
        return Path(env).expanduser().resolve()
    return repo_root() / 'third_party' / 'FunDPS'


def authors_root() -> Path:
    env = os.environ.get('SFR_AUTHORS_ROOT')
    if env:
        return Path(env).expanduser().resolve()
    return repo_root() / 'third_party' / 'authors'


def pylib_root() -> Path:
    return repo_root() / 'third_party' / 'pylib'


def data_file(*parts: str) -> Path:
    return data_root().joinpath(*parts)
