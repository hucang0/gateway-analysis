"""Command-line wrapper shared by the pancreas scripts of the original analysis.

run_renderer(description, render_fn) parses one option, --force (recompute tables that already exist), and calls
render_fn(force=...). Used by build_pancreas_derived_tables.py.
"""
from __future__ import annotations
import argparse
from pathlib import Path
def run_renderer(description, render_fn):
    parser=argparse.ArgumentParser(description=description)
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args()
    render_fn(force=args.force)
