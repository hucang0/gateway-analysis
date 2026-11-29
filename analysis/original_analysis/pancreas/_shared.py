from __future__ import annotations
import argparse
from pathlib import Path
def run_renderer(description, render_fn):
    parser=argparse.ArgumentParser(description=description)
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args()
    render_fn(force=args.force)
