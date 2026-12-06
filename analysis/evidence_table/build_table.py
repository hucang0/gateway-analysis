#!/usr/bin/env python
"""Evidence table behind Fig. 11 and result table R3: one row per annotated boundary (27 rows).

Aggregation only. Every value is read from an existing analysis output (paths relative to the work folder,
``<work>/<analysis name>/...``, ``work_dir`` of analysis/paths.yaml); nothing is refit or retested. The only
computation is the family-wide BH over the 23 boundaries that pass the interface test (Methods, "Boundary-level test
and specificity nulls"), with a sensitivity BH over the members that have a full null budget.

The table is filled block by block (``Table.set``); each block reads one group of analysis outputs, named in the
``S_*`` constants at the top of the block:
   1-2  identity and interface test          gate1_calibration/boundaries27.csv
   3    localization                          nulls/atlases/localization/
   4    recurrence in an independent unit     evidence_table/scorecard_wide.csv (scorecard.py; run it first)
   5    held-out genes                        heldout/..., nulls/atlases/pancreas/
   6    boundary-level test, family BH        nulls/{atlases,gastrulation,wot}/boundary_pvalues.csv
   7    summed-doublet model                  doublets/out/
   8    depth diagnostics                     depth/e4b/
   9    scVI vs BMI-scVI (interface test, program test)   scvi_vs_bmiscvi/
   10   label sensitivity                     labels/
   11   WOT same-day fate and classifiers     wot_sameday/, fate_vs_daynull/, heldout/wot_classifier/,
                                              fate_by_representation/
   12   reference methods and benchmark       comparators/, benchmark/
   13   velocity occupancy (not reported)     depth/flux.csv
   14   threshold and depth sensitivity       threshold_depth/
   15   enrichment (result table R6)          enrichment/
The column names carry the block (g1_*, loc_*, e3_*, ho_*, bt_*, dbl_*, depth_*, rep_*, lab_*, wot*_*, cmp_*, k6_*,
flux_*, thr_*, enr_*; sc_* are the scorecard calls). Several blocks also read outputs of analyses that the paper does
not report (velocity occupancy, a signature transfer test, an earlier classifier variant) and the RESULT.md run
summaries of several analyses, for cross-checks only (analysis/README.md, "Not included"). Missing optional inputs
are listed as pending columns in master_table.md.

Run:  python analysis/evidence_table/build_table.py   (seconds; after evidence_table/scorecard.py)
Outputs (in <work>/evidence_table/):
  master_table.csv (wide, one row per boundary; read by supplement/tables/build_tables.py for table R3 and by the
  figure scripts), master_table_long.csv (one row per value with its source file), master_table_columns.csv
  (description and source of every column), master_table.md (readable summary), discrepancies.md and
  discrepancies_auto.csv (cross-checks between sources), config.yaml, manifest.json (SHA-256 of every input).
Curated (hand-written) discrepancy notes are copied into discrepancies.md on every run if a file
discrepancies_curated.md exists next to this script.
"""
import os
import re
import sys
import json
import math
import hashlib
import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as PATHS  # noqa: E402  (the name P is the path helper below)

WORK = str(PATHS.WORK)
OUT = str(PATHS.out('evidence_table'))
CODE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)

USED = {}          # relpath -> role
AUTO_DISC = []     # programmatic discrepancy records
PENDING = []       # (block, columns, reason)


def P(*a):
    return os.path.join(WORK, *a)


def rd(rel, role=''):
    """Read a work-folder file (CSV or JSON, NaN read as null) and record it, with its role, for the manifest."""
    USED[rel] = role or USED.get(rel, '')
    path = P(rel)
    if rel.endswith('.json'):
        with open(path) as fh:
            return json.loads(fh.read().replace('NaN', 'null'))
    return pd.read_csv(path)


def exists(rel):
    return os.path.exists(P(rel))


def txt(rel):
    USED[rel] = USED.get(rel, '') or 'text (RESULT / status)'
    with open(P(rel)) as fh:
        return fh.read()


def mtime(rel):
    return datetime.datetime.fromtimestamp(os.path.getmtime(P(rel))).strftime('%Y-%m-%d %H:%M')


def clean(v):
    """Plain Python value for the table: NumPy scalars -> bool/int/float, NaN and empty strings -> None."""
    if v is None:
        return None
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        v = float(v)
        if math.isnan(v):
            return None
        return v
    if isinstance(v, str) and v.strip() == '':
        return None
    return v


def disc(item, a_val, a_src, b_val, b_src, used, note='', kind='CSV vs CSV'):
    """Record a disagreement between two sources (value and file of each, and which one the table uses)."""
    AUTO_DISC.append(dict(kind=kind, item=item, value_A=a_val, source_A=a_src,
                          value_B=b_val, source_B=b_src, used_in_table=used, note=note))


# ----------------------------------------------------------------------------------------------
# Table container
# ----------------------------------------------------------------------------------------------
class Table:
    """Wide table keyed by (dataset, pair), with the block, description and source file of every column and a
    long form (one record per value with its source)."""

    def __init__(self, keys):
        self.keys = keys
        self.wide = {k: {} for k in keys}
        self.cols = []
        self.colinfo = {}
        self.long = {}

    def set(self, key, col, val, src, block, desc=''):
        """Set one value. The first call for a column fixes its block and source; the first non-empty ``desc`` is
        kept as its description. Unknown boundary keys raise KeyError."""
        if key not in self.wide:
            raise KeyError(key)
        if col not in self.colinfo:
            self.cols.append(col)
            self.colinfo[col] = dict(block=block, description=desc, source=src)
        elif desc and not self.colinfo[col]['description']:
            self.colinfo[col]['description'] = desc
        val = clean(val)
        self.wide[key][col] = val
        self.long[(key, col)] = dict(dataset=key[0], pair=key[1], block=block, metric=col,
                                     value=val, source=src)

    def get(self, key, col, default=None):
        v = self.wide[key].get(col, default)
        return default if v is None else v


ATLAS = {'pancreas': 'Pancreas E15.5', 'pancreas_e14': 'Pancreas E14.5', 'gastrulation': 'Gastrulation',
         'kidney': 'Kidney', 'wot_serum': 'WOT serum', 'wot_2i': 'WOT 2i'}
# abbreviated state names of the Fig. 11 boundary labels (pair_short)
ABBR = {'Anterior Primitive Streak': 'APS', 'Def. endoderm': 'DE', 'Paraxial mesoderm': 'Paraxial',
        'Somitic mesoderm': 'Somitic', 'Forebrain-Midbrain-Hindbrain': 'FMH', 'Neural crest': 'NC',
        'Intermediate mesoderm': 'Intermediate', 'Rostral neurectoderm': 'Rostral NE',
        'Haematoendothelial progenitors': 'Haemato.', 'Mixed mesoderm': 'Mixed',
        'Pre-endocrine': 'Pre-endo'}


def short_pair(pair):
    return '–'.join(ABBR.get(x, x) for x in pair.split('|'))


# ----------------------------------------------------------------------------------------------
# Block 1 + 2: identity and the interface test
# The 27 annotated boundaries and their interface-test result on the full-depth BMI-scVI latent
# (gate1_calibration/run_real.py). Their order is the row order of every output.
# ----------------------------------------------------------------------------------------------
S_B27 = 'gate1_calibration/boundaries27.csv'
b27 = rd(S_B27, 'identity, Gate 1, family membership')
KEYS = list(zip(b27.dataset, b27.pair))
T = Table(KEYS)
B27 = {(r.dataset, r.pair): r for r in b27.itertuples()}

for r in b27.itertuples():
    k = (r.dataset, r.pair)
    s = S_B27
    T.set(k, 'atlas', ATLAS[r.dataset], s, '1_identity', 'atlas name')
    T.set(k, 'pair_short', short_pair(r.pair), s, '1_identity', 'abbreviated pair')
    T.set(k, 'a', r.a, s, '1_identity', 'state A')
    T.set(k, 'b', r.b, s, '1_identity', 'state B')
    T.set(k, 'label_key', r.label_key, s, '1_identity', 'obs label key')
    T.set(k, 'n_A', r.n_A, s, '1_identity', 'cells labelled A')
    T.set(k, 'n_B', r.n_B, s, '1_identity', 'cells labelled B')
    T.set(k, 'g1_pass', r.passed, s, '2_gate1', 'locked Gate 1 passes (frozen X_bmi_joint, full data)')
    T.set(k, 'g1_J', r.coh_J, s, '2_gate1', 'balanced coherence J')
    T.set(k, 'g1_n_contact', r.n_contact, s, '2_gate1', 'contact-set size |C|')
    T.set(k, 'g1_n_gateway', r.n_gateway, s, '2_gate1', 'gateway cells (surviving components)')
    T.set(k, 'g1_third_state', r.flagged_third_state, s, '2_gate1', 'third-state flag (>20% third label)')
    T.set(k, 'g1_hist_n_gateway', r.historical_n_gateway, s, '2_gate1',
          'historical fixed gateway count (B0h percentile rule)')

# ----------------------------------------------------------------------------------------------
# Block 3: localization
# Localization test of the 23 boundaries that pass the interface test (nulls_and_fate/atlas_nulls/localization.py):
# primary rule and fixed-resolution sensitivity (0.5, 2.0). The boundary category (localized interface, broad overlap
# zone, no interface) is set here from the interface test and the primary localization call.
# ----------------------------------------------------------------------------------------------
S_LOC = 'nulls/atlases/localization/localization.csv'
S_LOCS = 'nulls/atlases/localization/localization_sensitivity.csv'
loc = rd(S_LOC, 'localization (primary rule)')
locs = rd(S_LOCS, 'localization sensitivity (res 0.5, 2.0)')
for r in loc.itertuples():
    k = (r.dataset, r.pair)
    T.set(k, 'loc_contact_ratio', r.contact_ratio, S_LOC, '3_localization', '|C| / min(n_A, n_B)')
    T.set(k, 'loc_resolution', r.resolution, S_LOC, '3_localization', 'Leiden resolution used by the primary rule')
    T.set(k, 'loc_n_subclusters', r.n_subclusters, S_LOC, '3_localization', 'subclusters in the null')
    T.set(k, 'loc_null_q50', r.null_q50, S_LOC, '3_localization', 'null median contact ratio')
    T.set(k, 'loc_p', r.p, S_LOC, '3_localization', 'lower-tail permutation p (999)')
    T.set(k, 'loc_p_BH', r.p_BH, S_LOC, '3_localization', 'BH over 23')
    T.set(k, 'loc_localized', r.localized, S_LOC, '3_localization', 'p_BH <= 0.05 (primary rule)')
    if r.n_contact != B27[k].n_contact:
        disc(f'{k}: n_contact', r.n_contact, S_LOC, B27[k].n_contact, S_B27, S_B27)
    if (r.n_A, r.n_B) != (B27[k].n_A, B27[k].n_B):
        disc(f'{k}: n_A/n_B', (r.n_A, r.n_B), S_LOC, (B27[k].n_A, B27[k].n_B), S_B27, S_B27)
for r in locs.itertuples():
    k = (r.dataset, r.pair)
    tag = 'r05' if abs(r.resolution - 0.5) < 1e-9 else 'r20'
    T.set(k, f'loc_{tag}_p_BH', r.p_BH, S_LOCS, '3_localization', f'p_BH at fixed resolution {r.resolution}')
    T.set(k, f'loc_{tag}_localized', r.localized, S_LOCS, '3_localization', f'localized at resolution {r.resolution}')

for k in KEYS:
    if not T.get(k, 'g1_pass'):
        cat = 'no interface'
    elif T.get(k, 'loc_localized'):
        cat = 'localized interface'
    else:
        cat = 'broad overlap zone'
    T.set(k, 'category', cat, f'{S_B27} + {S_LOC}', '0_summary',
          'no interface (Gate 1 fails) / localized interface / broad overlap zone')

# ----------------------------------------------------------------------------------------------
# Block 4 (recurrence in an independent unit) and the scorecard calls (block label '14_scorecard'; not the same
# block as '14_threshold_depth' below)
# The independent unit and the "<n> gateway cells, J=<J>" text of the recurrence are taken from scorecard.py's text
# value; build_tables.py parses the numbers from e3_detail.
# ----------------------------------------------------------------------------------------------
S_SC = 'evidence_table/scorecard_wide.csv'  # written by scorecard.py
sc = rd(S_SC, 'recurrence in an independent unit; scorecard calls')
SC = {(r['dataset'], r['pair']): r for _, r in sc.iterrows()}
for k, r in SC.items():
    v = r['recurrence_value'] if isinstance(r['recurrence_value'], str) else None
    unit = v.split(':')[0] if v else ('no independent unit' if r['recurrence'] == 'not testable' and T.get(k, 'g1_pass') else None)
    T.set(k, 'e3_unit', unit, S_SC, '4_recurrence', 'independent biological unit')
    T.set(k, 'e3_result', r['recurrence'], S_SC, '4_recurrence', 'Gate 1 also passes in the independent unit')
    T.set(k, 'e3_detail', v, S_SC, '4_recurrence', 'unit gateway cells and J')
    for c in ['gate1', 'localized', 'recurrence', 'heldout_genes', 'depth', 'heldout_and_depth', 'fate', 'scvi', 'labels', 'flux']:
        T.set(k, f'sc_{c}', r[c], S_SC, '14_scorecard', f'evidence summary call {c}')
    T.set(k, 'sc_demonstrated', r['demonstrated'], S_SC, '14_scorecard', 'scorecard criteria 1-4 pass (strict depth reading)')
    T.set(k, 'sc_demonstrated_IUT', r['demonstrated_under_depth_IUT_reading'], S_SC, '14_scorecard',
          'scorecard criteria 1-4 pass with the secondary (IUT) depth reading')

# ----------------------------------------------------------------------------------------------
# Block 5: held-out genes
# Count-split calls (pancreas test part; WOT test part) and the replication of discovery genes in an independent
# unit: pancreas E15.5 -> E14.5 (pancreas_rep.py), gastrulation discovery -> held-out embryo pools (heldout/
# gastrulation/), kidney discovery -> held-out animals (kidney_tables.py), WOT serum -> 2i/LIF (heldout/wot/run_ii.py).
# In the column names, "frozen" = discovery genes and "confirmed" = replicated at q < 0.1 (BH over the discovery list).
# ----------------------------------------------------------------------------------------------
B5 = '5_heldout'
S_PCALLS = 'nulls/atlases/pancreas/gene_calls_testfold_tmm_groups.csv'
pcalls = rd(S_PCALLS, 'pancreas count-split test-fold glmGamPoi calls')
pc = pcalls.groupby(['dataset', 'pair', 'direction']).size().unstack(fill_value=0)

S_E15SUM = 'heldout/atlases/pancreas_e15_to_e14/gate2_tmm_groups/e15_genetest_summary.csv'
S_E15REP = 'heldout/atlases/pancreas_e15_to_e14/gate2_tmm_groups/replication_e15_to_e14.csv'
S_E14G1 = 'heldout/atlases/pancreas_e15_to_e14/gate2_tmm_groups/e14_gate1_retrained.csv'
e15sum = rd(S_E15SUM, 'E15.5 frozen lists (K)').set_index('pair')
e15rep = rd(S_E15REP, 'E15.5 -> E14.5 replication')
e14g1 = rd(S_E14G1, 'E14.5 gene-disjoint retrain Gate 1').set_index('pair')

S_GREP = 'heldout/gastrulation/out/run_offset_tmm_groups/replication.csv'
S_GCOH = 'heldout/gastrulation/out/run_offset_tmm_groups/coherence.csv'
grep_ = rd(S_GREP, 'gastrulation held-out replication')
gcoh = rd(S_GCOH, 'gastrulation coherence')
GCODE = {'APS_DE': 'Anterior Primitive Streak|Def. endoderm', 'PAR_SOM': 'Paraxial mesoderm|Somitic mesoderm',
         'FMH_NC': 'Forebrain-Midbrain-Hindbrain|Neural crest',
         'HAE_MIX': 'Haematoendothelial progenitors|Mixed mesoderm'}

S_KREP = 'heldout/atlases/kidney/replication_kidney_strict.csv'
S_KDISC = 'heldout/atlases/kidney/strict/gate2_tmm_groups/discovery_genetest_summary.csv'
S_KCG1 = 'heldout/atlases/kidney/strict/gate2_tmm_groups/confirmation_gate1.csv'
krep = rd(S_KREP, 'kidney held-out replication (strict design)')
kdisc = rd(S_KDISC, 'kidney frozen lists (strict discovery)').set_index('pair')
kcg1 = rd(S_KCG1, 'kidney confirmation Gate 1 (strict)').set_index('pair')

S_WSER = 'heldout/wot/out/v2_serum_real_tmm_groups.json'
S_W2I = 'heldout/wot/out/v2_2i_real_tmm_groups.json'
S_WREP = 'heldout/wot/out/ii_tmm_groups/replication.json'
S_WCOH = 'heldout/wot/out/ii_tmm_groups/coherence.json'
wser = rd(S_WSER, 'WOT serum count-split Gate 1/Gate 2')
w2i = rd(S_W2I, 'WOT 2i count-split Gate 1/Gate 2')
wrep = rd(S_WREP, 'WOT serum -> 2i replication')
wcoh = rd(S_WCOH, 'WOT serum -> 2i coherence')

# the three pancreas boundaries annotated at both stages (E15.5 discovery genes replicated at E14.5)
E15_SHARED = ['Ngn3 high EP|Pre-endocrine', 'Pre-endocrine|Alpha', 'Pre-endocrine|Beta']


def set_rep(k, src, K_bell, K_valley, conf_bell, conf_valley, rate, lo, hi, q99, pnull, passP):
    """Set the replication columns (ho_*) of boundary ``k``: discovery list sizes, replicated counts, the bell
    replication rate with its Wilson interval, the expression-matched null and the replication criterion
    (``passP``, the stored pass_P flag of the replication analysis)."""
    T.set(k, 'ho_frozen_bell', K_bell, src, B5, 'frozen discovery bell genes K')
    T.set(k, 'ho_frozen_valley', K_valley, src, B5, 'frozen discovery valley genes')
    T.set(k, 'ho_confirmed_bell', conf_bell, src, B5, 'bell genes confirmed (one-sided, BH over K, q<0.1)')
    T.set(k, 'ho_confirmed_valley', conf_valley, src, B5, 'valley genes confirmed')
    T.set(k, 'ho_rate_bell', rate, src, B5, 'bell replication rate')
    T.set(k, 'ho_rate_bell_lo', lo, src, B5, 'Wilson 95% CI low')
    T.set(k, 'ho_rate_bell_hi', hi, src, B5, 'Wilson 95% CI high')
    T.set(k, 'ho_null_q99_bell', q99, src, B5, 'expression-matched null 99th percentile (bell)')
    T.set(k, 'ho_p_vs_null_bell', pnull, src, B5, 'empirical p of the rate vs the matched null')
    T.set(k, 'ho_pass_P', passP, src, B5, 'replication criterion: rate >= 0.3 and above null q99')


# per boundary, by dataset: pancreas (count split, plus the E15.5 -> E14.5 replication for the three shared
# boundaries), gastrulation, kidney (no discovery list when the interface test fails in the discovery animals),
# WOT serum (count split; serum genes replicated in 2i/LIF), WOT 2i/LIF (count split)
for k in KEYS:
    ds, pair = k
    if not T.get(k, 'g1_pass'):
        T.set(k, 'ho_set_definition', 'none (Gate 1 fails)', S_B27, B5, 'held-out design and sets')
        continue
    if ds in ('pancreas', 'pancreas_e14'):
        bell = int(pc.loc[(ds, pair), 'bell']) if (ds, pair) in pc.index else 0
        val = int(pc.loc[(ds, pair), 'valley']) if (ds, pair) in pc.index else 0
        stage = 'E15.5' if ds == 'pancreas' else 'E14.5'
        T.set(k, 'ho_split_bell', bell, S_PCALLS, B5, 'count-split test-fold glmGamPoi bell calls')
        T.set(k, 'ho_split_valley', val, S_PCALLS, B5, 'count-split test-fold glmGamPoi valley calls')
        if pair in E15_SHARED:
            sub = e15rep[e15rep.pair == pair].set_index('family')
            b, v = sub.loc['bell'], sub.loc['valley']
            set_rep(k, S_E15REP, int(b.K), int(v.K), int(b.confirmed), int(v.confirmed), b.rate, b.ci_lo, b.ci_hi,
                    b.null_q99, b.p_vs_null, bool(b.pass_P))
            if int(e15sum.loc[pair, 'n_bell']) != int(b.K) or int(e15sum.loc[pair, 'n_valley']) != int(v.K):
                disc(f'{k}: frozen K', (e15sum.loc[pair, 'n_bell'], e15sum.loc[pair, 'n_valley']), S_E15SUM,
                     (b.K, v.K), S_E15REP, S_E15REP)
            n14 = int(e14g1.loc[pair, 'n_gateway'])
            if ds == 'pancreas':
                T.set(k, 'ho_set_definition',
                      'frozen: glmGamPoi calls at E15.5 full depth on the Gate 1 set; confirmed: E14.5 full depth, '
                      f'gateway cells from an E14.5 gene-disjoint retrain ({n14} cells); also E15.5 count-split '
                      'test-fold calls', f'{S_E15SUM}; {S_E14G1}', B5)
                T.set(k, 'ho_unit', 'E14.5 atlas (other stage)', S_E15REP, B5, 'confirmation unit')
            else:
                T.set(k, 'ho_set_definition',
                      'this boundary is the confirmation unit of the E15.5 -> E14.5 design (same numbers as the E15.5 '
                      f'row; {n14} E14.5 gateway cells from the gene-disjoint retrain); also E14.5 count-split '
                      'test-fold calls', f'{S_E15REP}; {S_E14G1}', B5)
                T.set(k, 'ho_unit', 'E14.5 (this boundary, as confirmation unit of E15.5 frozen genes)', S_E15REP, B5)
        else:
            T.set(k, 'ho_set_definition',
                  f'count split within {stage} (NB, eps 0.5): training-fold Gate 1, glmGamPoi calls on the test fold; '
                  'no second unit', S_PCALLS, B5)
            T.set(k, 'ho_unit', f'{stage} count-split test fold (held-out counts, same cells)', S_PCALLS, B5)
    elif ds == 'gastrulation':
        code = [c for c, p in GCODE.items() if p == pair][0]
        r = grep_[grep_.boundary == code].iloc[0]
        set_rep(k, S_GREP, int(r.K_bell), int(r.K_valley), int(r.confirmed_bell), int(r.confirmed_valley),
                r.rate_bell, r.rate_bell_lo, r.rate_bell_hi, r.null_bell_q99, r.null_bell_p, bool(r.pass_P))
        T.set(k, 'ho_set_definition',
              'embryo-pool split within stage: frozen = glmGamPoi calls in discovery pools (Gate 1 on discovery-only '
              f'Z_D); confirmed in confirmation pools, gateway cells from gene-disjoint Z_R ({int(r.n_gateway_conf)} cells)',
              S_GREP, B5)
        T.set(k, 'ho_unit', 'confirmation embryo pools (10)', S_GREP, B5)
        c = gcoh[(gcoh.boundary == code) & (gcoh.list == 'bell') & (gcoh.with_covariates)].iloc[0]
        T.set(k, 'ho_coherence_p', c.p, S_GCOH, B5, 'coherence of frozen bell list in held-out gateway cells (with covariates)')
    elif ds == 'kidney':
        sub = krep[krep.pair == pair].set_index('family')
        if pair in kdisc.index:
            Kb, Kv = int(kdisc.loc[pair, 'n_bell']), int(kdisc.loc[pair, 'n_valley'])
            ncg = int(kcg1.loc[pair, 'n_gateway'])
            T.set(k, 'ho_set_definition',
                  'animal split within time point (strict): frozen = glmGamPoi calls in discovery animals (replicates 2+3, '
                  f'discovery-only BMI-scVI); confirmed in replicate-1 animals, gene-disjoint retrain ({ncg} cells)',
                  f'{S_KDISC}; {S_KCG1}', B5)
            T.set(k, 'ho_unit', 'confirmation animals (replicate 1, 6 animals)', S_KREP, B5)
            if 'bell' in sub.index:
                b = sub.loc['bell']
                cv = sub.loc['valley'].confirmed if 'valley' in sub.index else None
                cv = 0 if (cv is None or pd.isna(cv)) and Kv == 0 else cv
                set_rep(k, S_KREP, Kb, Kv, int(b.confirmed), None if cv is None or pd.isna(cv) else int(cv), b.rate,
                        b.ci_lo, b.ci_hi, b.null_q99, b.p_vs_null, bool(b.pass_P))
            else:
                T.set(k, 'ho_frozen_bell', Kb, S_KDISC, B5)
                T.set(k, 'ho_frozen_valley', Kv, S_KDISC, B5)
                T.set(k, 'ho_note', 'no frozen genes (discovery glmGamPoi made no call)', S_KREP, B5, 'note')
        else:
            T.set(k, 'ho_set_definition', 'animal split (strict): Gate 1 fails in the discovery animals (J = 0.482); '
                  'no frozen list', S_KREP, B5)
            T.set(k, 'ho_unit', 'confirmation animals (replicate 1)', S_KREP, B5)
            T.set(k, 'ho_note', 'not assessable: no discovery interface', S_KREP, B5, 'note')
    elif ds == 'wot_serum':
        rb = wrep['routes'][wrep['primary_route']]
        b, v = rb['bell'], rb['valley']
        T.set(k, 'ho_split_bell', wser['n_bell_glm'], S_WSER, B5)
        T.set(k, 'ho_split_valley', wser['n_valley_glm'], S_WSER, B5)
        set_rep(k, S_WREP, b['K'], v['K'], b['confirmed'], v['confirmed'], b['rate'], b['rate_ci95'][0],
                b['rate_ci95'][1], b['null_q99'], b['p_vs_null'], bool(rb['pass_P']))
        T.set(k, 'ho_set_definition',
              f"NB count split within serum: training-fold Gate 1 ({wser['n_gateway']} cells), frozen = test-fold "
              f"glmGamPoi calls; confirmed in 2i at full depth, gateway cells from a 2i retrain without the frozen genes "
              f"({rb['n_gateway_tested']} 2i-exclusive cells)", f'{S_WSER}; {S_WREP}', B5)
        T.set(k, 'ho_unit', 'WOT 2i (other condition, full depth)', S_WREP, B5)
        key = 'retrain_2i|deconvolution|bell|with_covariates'
        T.set(k, 'ho_coherence_p', wcoh[key]['p'], S_WCOH, B5)
        if wcoh[key].get('offset') != 'deconvolution':
            disc('WOT coherence offset label', key.split('|')[1], f'{S_WCOH} (key)', wcoh[key].get('offset'),
                 f'{S_WCOH} (field "offset")', 'p value only',
                 'deconvolution-keyed entries record offset = logL inside; deconvolution is the primary offset. '
                 'Metadata inconsistency; p values differ between the deconvolution and logL keys, so the runs differ.',
                 kind='metadata')
    elif ds == 'wot_2i':
        T.set(k, 'ho_split_bell', w2i['n_bell_glm'], S_W2I, B5)
        T.set(k, 'ho_split_valley', w2i['n_valley_glm'], S_W2I, B5)
        T.set(k, 'ho_set_definition',
              f"NB count split within 2i: training-fold Gate 1 ({w2i['n_gateway']} cells, third-state flagged), "
              'test-fold glmGamPoi calls; 2i is the confirmation unit of the serum list (see WOT serum row)',
              S_W2I, B5)
        T.set(k, 'ho_unit', '2i count-split test fold (held-out counts, same cells)', S_W2I, B5)

# ----------------------------------------------------------------------------------------------
# Block 6: boundary-level test + family BH
# Raw boundary p-values of the three null analyses (atlas_nulls/assemble.py, gastrulation_nulls/summarize.py,
# wot_nulls/summarize.py). The glmGamPoi count and short notes are parsed from the free-text 'notes' column. A member
# enters the BH over the family of 23 with its p only if its full budget of 999 null sets was reached; otherwise it
# enters at p = 1. The sensitivity BH leaves those members out. A named program needs family q <= 0.05 and at least
# one glmGamPoi gene call on held-out counts.
# ----------------------------------------------------------------------------------------------
B6 = '6_boundary_test'
S_BPA = 'nulls/atlases/boundary_pvalues.csv'
S_BPG = 'nulls/gastrulation/boundary_pvalues.csv'
S_BPW = 'nulls/wot/boundary_pvalues.csv'
bp = []
for s in (S_BPA, S_BPG, S_BPW):
    d = rd(s, 'boundary-level p (family of 23)')
    d['_src'] = s
    bp.append(d)
bp = pd.concat(bp, ignore_index=True)
BP = {(r['dataset'], r['pair']): r for _, r in bp.iterrows()}

fam = [k for k in KEYS if T.get(k, 'g1_pass')]
assert len(fam) == 23, len(fam)
missing = [k for k in fam if k not in BP]
extra = [k for k in BP if k not in fam]
if missing or extra:
    disc('family membership', missing, 'boundaries27 passing', extra, 'boundary_pvalues', '-', kind='coverage')

kconf = krep[krep.family == 'all'].set_index('pair')

for k in fam:
    r = BP[k]
    ds = k[0]
    src = r['_src']
    notes = str(r['notes'])
    T.set(k, 'bt_in_family', True, 'family of 23 (Gate-1-passing boundaries)', B6, 'member of the m = 23 family')
    T.set(k, 'bt_design', r['design'], src, B6, 'split design')
    if ds in ('gastrulation', 'kidney'):
        stat = 'score-path T: frozen discovery genes confirmed in the held-out unit (BH over K, q<0.1)'
        if ds == 'kidney':
            stat += '; contact sets subsampled to <= 500'
    else:
        stat = 'score-fallback T: bell + valley calls on the count-split test fold'
    T.set(k, 'bt_statistic', stat, src, B6, 'boundary statistic T (identical for observed and nulls)')
    T.set(k, 'bt_n_gateway_tested', r['n_gateway'], src, B6, 'gateway cells in the tested set (training fold / discovery / confirmation unit)')
    T.set(k, 'bt_K_tested', r['K_tested'], src, B6, 'genes tested (count split) or frozen list size (held-out unit)')
    T.set(k, 'bt_T_obs', r['T_obs'], src, B6, 'observed T (score fallback)')
    # glmGamPoi T: from the notes (count splits: "glmGamPoi T = n"; held-out units: replicated count); for kidney the
    # replicated count of the "all" list of replication_kidney_strict.csv replaces it
    tglm, tsrc = None, None
    m = re.search(r'glmGamPoi T ?= ?(\d+)', notes)
    if m:
        tglm, tsrc = int(m.group(1)), f'{src} (notes)'
    m = re.search(r'glmGamPoi path: K=(\d+) \(bell (\d+)\), confirmed (\d+)', notes)
    if m:
        tglm, tsrc = int(m.group(3)), f'{src} (notes)'
    if ds == 'kidney':
        if k[1] in kconf.index and k[1] in kdisc.index:
            c = kconf.loc[k[1], 'confirmed']
            tglm = 0 if pd.isna(c) else int(c)
            tsrc = f'{S_KREP} (family = all, confirmed)'
    T.set(k, 'bt_T_glm', tglm, tsrc or src, B6,
          'glmGamPoi count: test-fold bell+valley calls (count split) or glmGamPoi-confirmed frozen genes (held-out unit)')
    T.set(k, 'bt_n_null', r['n_null'], src, B6, 'null budget reached')
    T.set(k, 'bt_p_raw', r['p_boundary'], src, B6, 'raw boundary p = (1 + #null T >= T_obs)/(1 + n_null)')
    T.set(k, 'bt_null_q95', r['null_T_q95'], src, B6, 'null T 95th percentile')
    T.set(k, 'bt_resolution_limited', bool(r['resolution_limited']), src, B6, 'resolution-limited (full null budget not reached)')
    # short notes
    sn = []
    m = re.search(r'common flank budget 600/600: T_obs (\d+), p ([\d.]+)', notes)
    if m:
        sn.append(f'common-flank (600/600) T_obs {m.group(1)}, p {m.group(2)}')
    m = re.search(r'exact glmGamPoi on 20 nulls: (\d+) >= observed', notes)
    if m:
        sn.append(f'exact glmGamPoi on 20 nulls: {m.group(1)} >= observed')
    m = re.search(r'sensitivity without depth matching \(not for the family\): n = (\d+), p = ([\d.]+)', notes)
    if m:
        sn.append(f'depth-unmatched sensitivity (not for family): n {m.group(1)}, p {m.group(2)}')
    if 'Gate 1 fails in the discovery half' in notes:
        sn.append('Gate 1 fails in the discovery animals (J = 0.482); T_obs = 0, p = 1 by convention')
    if 'T_obs = 0: no program' in notes:
        sn.append('T_obs = 0: no program whatever the null budget')
    if '[V] fails for nulls c/d' in notes:
        sn.append('[V] fails for nulls c/d (Gate 2 alone not interface-specific)')
    if 'third-state' in notes and ds.startswith('wot'):
        sn.append('training-fold contact component third-state flagged (21%)')
    m = re.search(r'focal=(yes|no)', notes)
    if m:
        T.set(k, 'bt_gastrulation_focal', m.group(1) == 'yes', src, B6, 'one of the three focal gastrulation boundaries')
    if ds == 'pancreas' and k[1] == 'Ngn3 low EP|Ngn3 high EP':
        sn.append('no glmGamPoi gene call (score T = 3)')
    T.set(k, 'bt_notes', '; '.join(sn) if sn else None, src, B6, 'notes extracted from boundary_pvalues.csv')
    # BH status
    p = r['p_boundary']
    nnull = r['n_null']
    if pd.isna(p) or nnull == 0:
        status = 'untestable/missing p (n_null = 0): enters primary BH with p = 1'
    elif bool(r['resolution_limited']):
        status = f'resolution-limited (n_null = {int(nnull)}): enters primary BH with p = 1'
    elif nnull < 999:
        status = f'n_null = {int(nnull)} < 999: enters primary BH with p = 1'
    else:
        status = 'tested (999 nulls)'
    T.set(k, 'bt_bh_status', status, 'family BH rule (Methods)', B6, 'how the member enters the family BH')
    T.set(k, 'bt_p_for_BH', p if status.startswith('tested') else 1.0, f'{src}; family BH rule (Methods)', B6,
          'p used in the family BH')


def bh(p):
    """Benjamini-Hochberg q-values (step-up, capped at 1), returned in the input order."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p, kind='mergesort')
    ranked = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.minimum(q, 1.0)
    out = np.empty(m)
    out[order] = q
    return out


# primary BH over all 23 members (p = 1 for members without a full null budget) and sensitivity BH over the
# members with a full budget (M_SENS of them; the column names carry the number, bt_q_BH20_sens in the stored table)
p23 = [T.get(k, 'bt_p_for_BH') for k in fam]
q23 = bh(p23)
tested = [k for k in fam if T.get(k, 'bt_bh_status').startswith('tested')]
q_t = bh([T.get(k, 'bt_p_for_BH') for k in tested])
QT = dict(zip(tested, q_t))
M_SENS = len(tested)
for k, q in zip(fam, q23):
    rl = T.get(k, 'bt_resolution_limited') or not T.get(k, 'bt_bh_status').startswith('tested')
    T.set(k, 'bt_q_BH23', q, 'computed here (BH, m = 23)', B6, 'family-wide BH q (primary; untestable members at p = 1)')
    sig = bool(q <= 0.05) and not rl
    T.set(k, 'bt_sig_BH23', sig, 'computed here', B6, 'q <= 0.05 and not resolution-limited')
    T.set(k, f'bt_q_BH{M_SENS}_sens', QT.get(k), f'computed here (BH, m = {M_SENS})', B6,
          f'sensitivity BH over the {M_SENS} members with a valid 999-null p')
    T.set(k, f'bt_sig_BH{M_SENS}_sens', (bool(QT[k] <= 0.05) if k in QT else None), 'computed here', B6)
    nglm = T.get(k, 'bt_T_glm')
    named = bool(sig and nglm is not None and nglm >= 1)
    T.set(k, 'bt_named_program', named, 'computed here (paper rule)', B6,
          'named program: family q <= 0.05 AND >= 1 glmGamPoi gene call')

# third-state flags of the sets actually tested (they can differ from the full-data interface-test flag):
# selection set = count-split training part (pancreas, WOT) or discovery unit (gastrulation, kidney);
# replication-unit set = held-out embryo pools or animals
S_PTF = {'pancreas': 'nulls/atlases/pancreas/pancreas/trainfold_gate1.csv',
         'pancreas_e14': 'nulls/atlases/pancreas/pancreas_e14/trainfold_gate1.csv'}
S_GCG1 = 'heldout/gastrulation/out/run_offset_tmm_groups/confirmation/gate1_confirmation.csv'
S_KDG1 = 'heldout/atlases/kidney/strict/discovery_gate1.csv'
gcg1 = rd(S_GCG1, 'gastrulation confirmation Gate 1').set_index('boundary')
kdg1 = rd(S_KDG1, 'kidney strict discovery Gate 1').set_index('pair')
for ds_, s_ in S_PTF.items():
    tf = rd(s_, 'pancreas training-fold Gate 1').set_index('pair')
    for pair, r in tf.iterrows():
        k = (ds_, pair)
        T.set(k, 'bt_flag_selection_set', bool(r['flagged_third_state']), s_, B6,
              'third-state flag of the selection set (training fold / discovery unit)')
        col = bp[(bp.dataset == ds_) & (bp.pair == pair)]['third_state_flag'].iloc[0]
        if bool(col) != bool(r['flagged_third_state']):
            disc(f'{k}: third-state flag of the tested set', f'third_state_flag = {bool(col)}', S_BPA,
                 f'flagged_third_state = {bool(r["flagged_third_state"])} (training fold)', s_,
                 f'{s_} (bt_flag_selection_set); full-data flag in g1_third_state',
                 'the boundary_pvalues column carries the full-data flag, not the flag of the training-fold set '
                 'that was tested; the atlas-nulls summary states the training-fold flag correctly', kind='column semantics')
for cond, js, s_ in (('wot_serum', wser, S_WSER), ('wot_2i', w2i, S_W2I)):
    T.set((cond, 'MET|IPS'), 'bt_flag_selection_set', bool(js['flagged_third_state']), s_, B6)
for k in fam:
    if k[0] == 'gastrulation':
        m = re.search(r'third-state flag disc=(True|False)', str(BP[k]['notes']))
        T.set(k, 'bt_flag_selection_set', m.group(1) == 'True', S_BPG + ' (notes)', B6)
        code = [c for c, p in GCODE.items() if p == k[1]][0]
        T.set(k, 'bt_flag_confirmation_set', bool(gcg1.loc[code, 'flagged_third_state']), S_GCG1, B6,
              'third-state flag of the confirmation-unit set')
    if k[0] == 'kidney':
        T.set(k, 'bt_flag_selection_set', bool(kdg1.loc[k[1], 'flagged_third_state']), S_KDG1, B6)
        T.set(k, 'bt_flag_confirmation_set', bool(kcg1.loc[k[1], 'flagged_third_state']), S_KCG1, B6)

# cross-checks for block 6
for (ds, pair) in fam:
    k = (ds, pair)
    if ds in ('pancreas', 'pancreas_e14'):
        tot = T.get(k, 'ho_split_bell', 0) + T.get(k, 'ho_split_valley', 0)
        if T.get(k, 'bt_T_glm') is not None and tot != T.get(k, 'bt_T_glm'):
            disc(f'{k}: glmGamPoi calls', T.get(k, 'bt_T_glm'), S_BPA + ' notes', tot, S_PCALLS, S_PCALLS)
    if ds == 'gastrulation':
        code = [c for c, p in GCODE.items() if p == pair][0]
        tg = int(grep_[grep_.boundary == code].T_glm.iloc[0])
        if tg != T.get(k, 'bt_T_glm'):
            disc(f'{k}: glmGamPoi confirmed', T.get(k, 'bt_T_glm'), S_BPG + ' notes', tg, S_GREP, S_BPG)
    if ds == 'wot_serum' and wser['T_glm'] != T.get(k, 'bt_T_glm'):
        disc(f'{k}: glmGamPoi T', T.get(k, 'bt_T_glm'), S_BPW, wser['T_glm'], S_WSER, S_BPW)
    if ds == 'wot_2i' and w2i['T_glm'] != T.get(k, 'bt_T_glm'):
        disc(f'{k}: glmGamPoi T', T.get(k, 'bt_T_glm'), S_BPW, w2i['T_glm'], S_W2I, S_BPW)
    if ds == 'kidney' and pair in kdisc.index:
        if int(kdisc.loc[pair, 'n_gateway']) != int(BP[k]['n_gateway']):
            disc(f'{k}: discovery n_gateway', BP[k]['n_gateway'], S_BPA, kdisc.loc[pair, 'n_gateway'], S_KDISC, S_BPA)

# ----------------------------------------------------------------------------------------------
# Block 7: summed-doublet model
# Primary fit per boundary (doublets/): maximum-likelihood A+B doublet fraction, the one-sided 95% upper limit
# rounded outward to the 0.01 grid (reported value), its spike-in coverage, and the coverage check at the stored
# inward grid point; WOT also has a within-library variant.
# ----------------------------------------------------------------------------------------------
B7 = '7_doublet'
S_DBLF = 'doublets/out/d1_fit.csv'
S_DBLR = 'doublets/out/d1_bounds_reported.csv'
dblf = rd(S_DBLF, 'doublet fit (inward-rounded grid bound)')
dblr = rd(S_DBLR, 'doublet bound, outward-rounded (reported)')
for _, r in dblr.iterrows():
    k = (r['dataset'], r['pair'])
    f = dblf[(dblf.dataset == k[0]) & (dblf.pair == k[1]) & (dblf.variant == r['variant'])].iloc[0]
    if r['variant'] == 'primary':
        T.set(k, 'dbl_n_set', r['n_set'], S_DBLR, B7, 'gateway cells fitted')
        T.set(k, 'dbl_f_hat', r['f_hat'], S_DBLR, B7, 'ML doublet-compatible fraction')
        T.set(k, 'dbl_w_hat', r['w_hat'], S_DBLR, B7, 'ML A/B singlet weight')
        T.set(k, 'dbl_Lambda0', r['Lambda0'], S_DBLR, B7, 'profile LR against f = 0 (> 2.71 rejects f = 0)')
        T.set(k, 'dbl_fU', r['bound_reported_outward'], S_DBLR, B7,
              'one-sided 95% upper bound, outward-rounded to the 0.01 grid (reported value)')
        T.set(k, 'dbl_fU_inward_stored', r['f_U_inward_stored'], S_DBLR, B7, 'superseded inward-rounded grid bound')
        T.set(k, 'dbl_fU_interp', r['f_U_interp_stored'], S_DBLR, B7, 'interpolated crossing')
        for c in ['0', '5', '10', '20']:
            T.set(k, f'dbl_cov_{c}', r[f'spikein_cov_{c}'], S_DBLR, B7, f'spike-in coverage of the outward bound at {c}%')
        T.set(k, 'dbl_cov_min', r['spikein_min_coverage_outward'], S_DBLR, B7, 'minimum spike-in coverage (outward)')
        T.set(k, 'dbl_validated', bool(r['spikein_passes_90pct_check']), S_DBLR, B7, 'coverage >= 0.90 at all fractions (outward)')
        T.set(k, 'dbl_le_0p10', bool(r['le_0.10']), S_DBLR, B7, 'f_U <= 0.10')
        T.set(k, 'dbl_validated_inward', bool(f['spikein_validated']), S_DBLF, B7,
              'coverage check under the original definition (stored inward grid point); the outward convention '
              'was adopted after results (post hoc)')
        T.set(k, 'dbl_cov_min_inward', f['spikein_min_coverage'],
              S_DBLF, B7, 'minimum spike-in coverage of the stored inward grid point')
        if int(r['n_set']) != int(T.get(k, 'g1_n_gateway')):
            disc(f'{k}: doublet n_set', r['n_set'], S_DBLR, T.get(k, 'g1_n_gateway'), S_B27, S_B27)
        if abs(float(f['f_U']) - float(r['f_U_inward_stored'])) > 1e-9:
            disc(f'{k}: inward f_U', f['f_U'], S_DBLF, r['f_U_inward_stored'], S_DBLR, S_DBLR)
    elif r['variant'] == 'within_library':
        T.set(k, 'dbl_wl_fU', r['bound_reported_outward'], S_DBLR, B7, 'WOT within-library variant, outward bound')
        T.set(k, 'dbl_wl_validated', bool(r['spikein_passes_90pct_check']), S_DBLR, B7, 'within-library variant validated')

# ----------------------------------------------------------------------------------------------
# Block 8: depth diagnostics
# Median UMI and detected genes of gateway cells, both flanks and simulated summed doublets, with one-sided
# Mann-Whitney p-values (doublets/depth.py).
# ----------------------------------------------------------------------------------------------
B8 = '8_depth'
S_DEPTH = 'depth/e4b/e4b_depth.csv'
dtab = rd(S_DEPTH, 'depth diagnostics')
for _, r in dtab.iterrows():
    k = (r['dataset'], r['pair'])
    for col, name, d in [('med_umi_G', 'depth_umi_G', 'median total UMI, gateway'),
                         ('med_umi_Aflank', 'depth_umi_A', 'median total UMI, A flank'),
                         ('med_umi_Bflank', 'depth_umi_B', 'median total UMI, B flank'),
                         ('dbl_summed_median_umi', 'depth_umi_dbl', 'median total UMI, simulated summed A+B doublets'),
                         ('med_genes_G', 'depth_genes_G', 'median detected genes, gateway'),
                         ('med_genes_Aflank', 'depth_genes_A', 'median detected genes, A flank'),
                         ('med_genes_Bflank', 'depth_genes_B', 'median detected genes, B flank'),
                         ('dbl_summed_median_genes', 'depth_genes_dbl', 'median detected genes, simulated doublets'),
                         ('p_umi_G_gt_A', 'depth_p_umi_gtA', 'one-sided MW p, gateway UMI > A'),
                         ('p_umi_G_gt_B', 'depth_p_umi_gtB', 'one-sided MW p, gateway UMI > B'),
                         ('p_genes_G_gt_A', 'depth_p_genes_gtA', 'one-sided MW p, gateway genes > A'),
                         ('p_genes_G_gt_B', 'depth_p_genes_gtB', 'one-sided MW p, gateway genes > B'),
                         ('E4b_primary_pass', 'depth_E4b_strict', 'depth check, strict pass'),
                         ('E4b_secondary_IUT_pass', 'depth_E4b_IUT', 'depth check, IUT pass')]:
        T.set(k, name, r[col], S_DEPTH, B8, d)
    if int(r['n_gateway']) != int(T.get(k, 'g1_n_gateway')):
        disc(f'{k}: depth-table n_gateway', r['n_gateway'], S_DEPTH, T.get(k, 'g1_n_gateway'), S_B27, S_B27)

# ----------------------------------------------------------------------------------------------
# Block 9: representation (scVI vs BMI-scVI on all atlases)
# Interface-test and localization calls with scVI (3 seeds) against BMI-scVI, and gateway-set Jaccard
# (representations/scvi_vs_bmiscvi/).
# ----------------------------------------------------------------------------------------------
B9 = '9_representation'
S_24 = 'scvi_vs_bmiscvi/per_boundary.csv'
pb = rd(S_24, 'scVI vs BMI-scVI per boundary')
for _, r in pb.iterrows():
    k = (r['dataset'], r['pair'])
    T.set(k, 'rep_scvi_n_pass', r['scvi_n_pass'], S_24, B9, 'scVI seeds (of 3) in which Gate 1 passes')
    T.set(k, 'rep_gate1_agree', r['gate1_robust'], S_24, B9, 'scVI majority Gate 1 call = BMI call')
    T.set(k, 'rep_bmi_call3', r['bmi_call3'], S_24, B9, 'BMI three-level call')
    T.set(k, 'rep_scvi_call3', r['scvi_majority_call3'], S_24, B9, 'scVI majority three-level call')
    T.set(k, 'rep_call3_agree', r['call3_robust'], S_24, B9, 'three-level call agrees')
    T.set(k, 'rep_jacc_bmi_scvi', r['jacc_gw_bmi_vs_scvi_median'], S_24, B9, 'gateway-set Jaccard BMI vs scVI (median of 3 seeds)')
    T.set(k, 'rep_jacc_scvi_seeds', r['jacc_gw_scvi_seed_pairs_median'], S_24, B9, 'scVI seed-to-seed Jaccard (median)')
    T.set(k, 'rep_bmi_contact_ratio', r['bmi_ratio'], S_24, B9, 'BMI contact ratio (all 27, incl. Gate-1 failures)')
    if int(r['bmi_n_gateway']) != int(T.get(k, 'g1_n_gateway')):
        disc(f'{k}: scVI-vs-BMI-scVI table, BMI n_gateway', r['bmi_n_gateway'], S_24, T.get(k, 'g1_n_gateway'), S_B27, S_B27)
    lr = T.get(k, 'loc_contact_ratio')
    if lr is not None and abs(lr - r['bmi_ratio']) > 1e-9:
        disc(f'{k}: contact ratio', r['bmi_ratio'], S_24, lr, S_LOC, S_LOC)
    if T.get(k, 'g1_pass') and (r['bmi_call3'] == 'interface') != bool(T.get(k, 'loc_localized')):
        disc(f'{k}: localization call', r['bmi_call3'], S_24, T.get(k, 'category'), S_LOC, S_LOC)

# ----------------------------------------------------------------------------------------------
# Block 9b: representation, program test (held-out designs; identical gene test on BMI- and scVI-selected cells)
# ----------------------------------------------------------------------------------------------
B9b = '9b_representation_gate2'
S_24G2 = 'scvi_vs_bmiscvi/gate2/list_comparison.csv'
S_24GR = 'scvi_vs_bmiscvi/gate2/gastrulation_replication_bmi_vs_scvi.csv'
G2UNIT = {'wot_serum_train': 'wot_serum', 'pancreas_train': 'pancreas', 'gastrulation_disc': 'gastrulation'}
G2DESIGN = {'wot_serum_train': 'serum count split, test fold', 'pancreas_train': 'E15.5 count split, test fold',
            'gastrulation_disc': 'gastrulation discovery pools (frozen lists)'}


def _tup(x):
    """Parse a stored '(lo, hi)' interval string; (None, None) when missing."""
    if isinstance(x, str):
        import ast
        return ast.literal_eval(x)
    return (None, None)


# program-test lists on BMI-scVI- and scVI (seed 42)-selected cells; the gastrulation replication of both
# (gastrulation_replication_bmi_vs_scvi.csv) was joined by hand (analysis/README.md, "Not included") and is optional
lc24 = rd(S_24G2, 'Gate 2 lists: BMI- vs scVI-selected cells (and cross-check against the held-out analyses\' lists)')
lc24['seed'] = lc24['seed'].astype(str)
for _, r in lc24[(lc24.comparison == 'BMI vs scVI') & (lc24.seed == '42')].iterrows():
    k = (G2UNIT[r['unit']], r['pair'])
    lo, hi = _tup(r.get('bell_frac_ref_in_other_ci'))
    T.set(k, 'rep_g2_design', G2DESIGN[r['unit']], S_24G2, B9b, 'Gate 2 design (same gene test, offset tmm_groups)')
    T.set(k, 'rep_g2_bell_bmi', r['n_bell_ref'], S_24G2, B9b, 'bell genes, BMI-scVI-selected cells')
    T.set(k, 'rep_g2_bell_scvi', r['n_bell_other'], S_24G2, B9b, 'bell genes, scVI (seed 42)-selected cells')
    T.set(k, 'rep_g2_bell_both', r.get('n_bell_both'), S_24G2, B9b, 'bell genes in both lists')
    T.set(k, 'rep_g2_bell_recovery', r.get('bell_frac_ref_in_other'), S_24G2, B9b, 'share of BMI bell genes recovered with scVI')
    T.set(k, 'rep_g2_bell_recovery_lo', lo, S_24G2, B9b, 'Wilson 95% CI low')
    T.set(k, 'rep_g2_bell_recovery_hi', hi, S_24G2, B9b, 'Wilson 95% CI high')
    T.set(k, 'rep_g2_valley_bmi', r.get('n_valley_ref'), S_24G2, B9b, 'valley genes, BMI-selected cells')
    T.set(k, 'rep_g2_valley_scvi', r.get('n_valley_other'), S_24G2, B9b, 'valley genes, scVI-selected cells')
    T.set(k, 'rep_g2_sign_agree', r.get('sign_agree_frac'), S_24G2, B9b, 'lfc sign agreement over genes called in either list')
    T.set(k, 'rep_g2_reading', r.get('reading'), S_24G2, B9b, 'reading (reproduced / partly / not)')
for _, r in lc24[lc24.comparison.str.startswith('cross-check')].iterrows():
    k = (G2UNIT[r['unit']], r['pair'])
    a_ = (int(r['n_bell_ref']), int(r['n_valley_ref']))
    b_ = (int(r['n_bell_other']), int(r['n_valley_other']))
    both_ = (int(r['n_bell_both']), int(r['n_valley_both']))
    if not (a_ == b_ == both_):
        disc(f'{k}: BMI-selected Gate 2 list, held-out analysis run vs single-session run', f'bell/valley {a_}', f'{S_24G2} (held-out list)',
             f'bell/valley {b_}, shared {both_}', f'{S_24G2} (single-session run)', 'rep_g2_* use the single-session run',
             'same cells and call; the WOT held-out analysis splits genes into 6 chunks (QL shrinkage over a different gene set)')
if not ((lc24.unit == 'wot_serum_train') & (lc24.comparison == 'BMI vs scVI')).any():
    PENDING.append(('9b_representation_gate2', 'rep_g2_* (WOT serum)', 'WOT serum scVI-seed-42 gene test not finished'))
if exists(S_24GR):
    gr24 = rd(S_24GR, 'gastrulation held-out replication, BMI vs scVI selection')
    for _, r in gr24.iterrows():
        k = ('gastrulation', GCODE[r['boundary']])
        T.set(k, 'rep_g2_conf_rate_bmi', r['bmi_rate'], S_24GR, B9b, 'held-out bell replication rate, BMI selection (scVI-vs-BMI-scVI run)')
        T.set(k, 'rep_g2_conf_rate_scvi', r['scvi_rate'], S_24GR, B9b, 'held-out bell replication rate, scVI seed 42 selection')
        T.set(k, 'rep_g2_conf_diff', r['diff'], S_24GR, B9b, 'scVI - BMI replication rate')
        T.set(k, 'rep_g2_conf_diff_lo', r['diff_lo'], S_24GR, B9b, '95% CI low')
        T.set(k, 'rep_g2_conf_diff_hi', r['diff_hi'], S_24GR, B9b, '95% CI high')

# ----------------------------------------------------------------------------------------------
# Block 10: labels (focal boundaries)
# Label sensitivity at the four focal boundaries (robustness/labels/summarize.py): gateway-set Jaccard at 10% label
# flips and the Leiden relabelling.
# ----------------------------------------------------------------------------------------------
B10 = '10_labels'
S_23 = 'labels/label_sensitivity_verdict.csv'
pv = rd(S_23, 'label sensitivity, criterion level (10% flips)')
LMAP = {'wot_MET_IPS': ('wot_serum', 'MET|IPS'), 'panc_PE_Alpha': ('pancreas', 'Pre-endocrine|Alpha'),
        'panc_PE_Beta': ('pancreas', 'Pre-endocrine|Beta'),
        'gast_APS_DE': ('gastrulation', 'Anterior Primitive Streak|Def. endoderm')}
for _, r in pv.iterrows():
    k = LMAP[r['boundary']]
    T.set(k, 'lab_focal', True, S_23, B10, 'focal boundary of the label-sensitivity analysis')
    T.set(k, 'lab_jaccard', r['jaccard_mean'], S_23, B10, 'gateway-set Jaccard at 10% flips (frozen X_bmi_joint)')
    T.set(k, 'lab_jaccard_lo', r['jaccard_ci_lo'], S_23, B10, '95% CI low')
    T.set(k, 'lab_jaccard_hi', r['jaccard_ci_hi'], S_23, B10, '95% CI high')
    T.set(k, 'lab_gate1_pass', r['gate1_pass'], S_23, B10, 'Gate 1 passes / runs at 10% flips')
    T.set(k, 'lab_meets_P', r['meets_P'], S_23, B10, 'criterion: Jaccard >= 0.5')
    T.set(k, 'lab_jaccard_trainfold', r['jaccard_mean_train'], S_23, B10, 'Jaccard at 10% flips, training-fold latent')
    T.set(k, 'lab_leiden_r1_pass', r['leiden_r1_pass'], S_23, B10, 'Gate 1 passes / runs under Leiden r = 1 relabelling')
    T.set(k, 'lab_annotation_sensitive', r['annotation_sensitive'], S_23, B10, 'annotation-sensitive flag')

# ----------------------------------------------------------------------------------------------
# Block 11: WOT extras
# Same-day fate (A1: top-decile F_iPSC against same-library matched MET cells; reported in table R3 as wot_A1_*),
# post hoc variants, held-out pluripotency (A2), the earlier classifier with nuisance fits on all cells (wot_clf_*;
# not reported), the serum signature scored in 2i/LIF (not reported), the day-structured null (fate_vs_daynull/),
# the classifier with every step inside the cross-validation (wot_nclf_*; reported) and fate by representation.
# ----------------------------------------------------------------------------------------------
B11 = '11_wot'
S_A1 = 'wot_sameday/out/a1_fipsc.csv'
S_A1ADJ = 'wot_sameday/out/a1_adjusted_model.csv'
S_A1LAB = 'wot_sameday/out/by_label_descriptive.csv'
S_A2 = 'wot_sameday/out/a2_pluripotency.csv'
a1 = rd(S_A1, 'WOT A1 same-day fate')
a1adj = rd(S_A1ADJ, 'WOT A1 adjusted model (post hoc)')
a1lab = rd(S_A1LAB, 'WOT A1 MET-labelled only (descriptive)')
a2 = rd(S_A2, 'WOT A2 held-out pluripotency')
for cond in ('serum', '2i'):
    k = (f'wot_{cond}', 'MET|IPS')
    r = a1[(a1.condition == cond) & (a1.set == 'primary') & (a1.pool == 'MET') & (a1.role == 'criterion')].iloc[0]
    T.set(k, 'wot_A1_logOR', r.mh_log_or, S_A1, B11, 'A1 primary: MH log-OR top-decile F_iPSC vs same-library MET (phase-matched)')
    T.set(k, 'wot_A1_lo', r.mh_log_or_lo, S_A1, B11, '95% CI low')
    T.set(k, 'wot_A1_hi', r.mh_log_or_hi, S_A1, B11, '95% CI high')
    r = a1[(a1.condition == cond) & (a1.set == 'primary') & (a1.pool == 'MET') & (a1.role == 'posthoc_nn_S_G2M_logL')].iloc[0]
    T.set(k, 'wot_A1_contmatch_logOR', r.mh_log_or, S_A1, B11, 'post hoc: matched on continuous S, G2M, log depth')
    T.set(k, 'wot_A1_contmatch_lo', r.mh_log_or_lo, S_A1, B11)
    T.set(k, 'wot_A1_contmatch_hi', r.mh_log_or_hi, S_A1, B11)
    r = a1adj[a1adj.condition == cond].iloc[0]
    T.set(k, 'wot_A1_adj_logOR', r.log_or_gateway, S_A1ADJ, B11, 'post hoc adjusted logistic model (library FE), log-OR')
    T.set(k, 'wot_A1_adj_lo', r.wald_lo, S_A1ADJ, B11, 'Wald 95% CI low')
    T.set(k, 'wot_A1_adj_hi', r.wald_hi, S_A1ADJ, B11, 'Wald 95% CI high')
    r = a1lab[(a1lab.condition == cond) & (a1lab.test == 'A1_F_iPSC') & (a1lab.set == 'primary') &
              (a1lab.gateway_label == 'MET') & (a1lab.pool == 'MET')].iloc[0]
    T.set(k, 'wot_A1_METonly_logOR', r.mh_log_or, S_A1LAB, B11, 'MET-labelled gateway cells only (descriptive)')
    T.set(k, 'wot_A1_METonly_lo', r.mh_log_or_lo, S_A1LAB, B11)
    T.set(k, 'wot_A1_METonly_hi', r.mh_log_or_hi, S_A1LAB, B11)
    r = a2[(a2.condition == cond) & (a2.set == 'countsplit') & (a2.pool == 'MET') & (a2.role == 'criterion')].iloc[0]
    T.set(k, 'wot_A2_pluri_diff', r.mean_diff, S_A2, B11, 'A2: held-out pluripotency score, gateway - matched MET')
    T.set(k, 'wot_A2_lo', r.mean_diff_lo, S_A2, B11)
    T.set(k, 'wot_A2_hi', r.mean_diff_hi, S_A2, B11)
    S_CLF = f'heldout/wot/out/classifier_{cond}_tmm_groups.json'
    c = rd(S_CLF, 'WOT non-nested classifier (withdrawn; not reported)')
    T.set(k, 'wot_clf_auroc', c['real']['auroc'], S_CLF, B11, 'nested-CV AUROC (test-fold counts)')
    T.set(k, 'wot_clf_auprc', c['real']['auprc'], S_CLF, B11, 'nested-CV AUPRC')
    T.set(k, 'wot_clf_prevalence', c['real']['prevalence'], S_CLF, B11, 'positive prevalence')
    T.set(k, 'wot_clf_null_auroc_q95', c['null_auroc_q95'], S_CLF, B11, 'null (100 pseudo-boundaries) AUROC 95th pct')
    T.set(k, 'wot_clf_null_auprc_q95', c['null_auprc_q95'], S_CLF, B11, 'null AUPRC 95th pct')
    T.set(k, 'wot_clf_p', c['p_auroc'], S_CLF, B11, 'empirical p (AUROC)')
    T.set(k, 'wot_clf_report_rule', c['report_rule_met'], S_CLF, B11, 'non-nested classifier: report rule met')

# serum same-day signature scored in 2i (not reported)
S_SIG = 'doublets/out/d2_module.csv'
sig = rd(S_SIG, 'WOT serum same-day signature scored in 2i (withdrawn)')
for cond, setname in (('2i', 'countsplit'), ('serum', 'countsplit')):
    k = (f'wot_{cond}', 'MET|IPS')
    for pool in ('MET', 'IPS'):
        r = sig[(sig.condition == cond) & (sig.set == setname) & (sig.pool == pool)].iloc[0]
        role = r.role
        T.set(k, f'wot_D2_vs{pool}', r.mean_diff, S_SIG, B11,
              f'18-gene serum same-day module, gateway - matched {pool} (test fold; {role})')
        T.set(k, f'wot_D2_vs{pool}_lo', r.mean_diff_lo, S_SIG, B11)
        T.set(k, f'wot_D2_vs{pool}_hi', r.mean_diff_hi, S_SIG, B11)

# same-day fate against the day-structured null
B11b = '11_wot'
S_32V = 'fate_vs_daynull/out/verdict.json'
S_32C = 'fate_vs_daynull/out/comparison.csv'
S_32S = 'fate_vs_daynull/out/per_set.csv'
if exists(S_32V) and exists(S_32C):
    v32 = rd(S_32V, 'fate vs day-structured null: verdict')
    c32 = rd(S_32C, 'fate vs day-structured null: real vs null comparison')
    s32 = rd(S_32S, 'fate vs day-structured null: per-set statistics')
    for cond in ('serum', '2i'):
        k = (f'wot_{cond}', 'MET|IPS')
        rr = s32[(s32.condition == cond) & (s32.family == 'real_v2') & (s32.exclusion == 'members')].iloc[0]
        T.set(k, 'wot32_real_METonly_logOR', rr.met_mh_log_or, S_32S, B11b,
              'day-null analysis: MET-only A1 log-OR, real training-fold set')
        T.set(k, 'wot32_real_lo', rr.met_mh_log_or_lo, S_32S, B11b)
        T.set(k, 'wot32_real_hi', rr.met_mh_log_or_hi, S_32S, B11b)
        for fam_, nm in (('d', 'nullD'), ('a', 'nullA'), ('c', 'nullC')):
            cr = c32[(c32.condition == cond) & (c32.statistic == 'met_mh_log_or') & (c32.real_set == 'real_v2') &
                     (c32.null_family == fam_)].iloc[0]
            T.set(k, f'wot32_{nm}_q95', cr.null_q95, S_32C, B11b, f'null ({fam_}) 95th percentile (non-NA sets)')
            T.set(k, f'wot32_{nm}_p', cr.p_empirical, S_32C, B11b, f'empirical p vs null ({fam_})')
            T.set(k, f'wot32_{nm}_n_nonNA', cr.n_null_nonNA, S_32C, B11b, f'non-NA null ({fam_}) sets')
            if fam_ == 'd':
                T.set(k, 'wot32_status', cr.status, S_32C, B11b, 'primary comparison status (null d)')
        T.set(k, 'wot32_frozen_METonly_logOR', v32['primary_real_frozen'][cond]['real'], S_32V, B11b,
              'day-null analysis: MET-only log-OR, frozen-latent set')
    T.set(('wot_serum', 'MET|IPS'), 'wot32_verdict', v32['primary_real_v2']['verdict'], S_32V, B11b, 'day-null analysis: primary verdict')
    T.set(('wot_2i', 'MET|IPS'), 'wot32_verdict', v32['primary_real_v2']['verdict'], S_32V, B11b)
    # cross-check: frozen MET-only equals the same-day descriptive value
    for cond in ('serum', '2i'):
        k = (f'wot_{cond}', 'MET|IPS')
        a, b = T.get(k, 'wot32_frozen_METonly_logOR'), T.get(k, 'wot_A1_METonly_logOR')
        if a is not None and b is not None and abs(a - b) > 1e-9:
            disc(f'{k}: MET-only log-OR (frozen set)', a, S_32V, b, S_A1LAB, S_A1LAB)
else:
    PENDING.append(('11_wot', 'wot32_*', 'fate_vs_daynull outputs not found'))

# classifier with every step inside the cross-validation (heldout/wot_classifier/nested.py); read when its
# RESULT.md exists
S_NCR = 'heldout/wot_classifier/RESULT.md'
NC_DONE = exists(S_NCR)
if NC_DONE:
    txt(S_NCR)
    for cond in ('serum', '2i'):
        k = (f'wot_{cond}', 'MET|IPS')
        S_ND = f'heldout/wot_classifier/out/nested_{cond}.json'
        if not exists(S_ND):
            PENDING.append(('11_wot', f'wot_nclf_* ({cond})', f'{S_ND} not found'))
            continue
        c = rd(S_ND, 'WOT fully nested classifier')
        T.set(k, 'wot_nclf_auroc', c['real']['auroc'], S_ND, B11, 'fully nested CV AUROC (all nuisance fits inside the CV)')
        T.set(k, 'wot_nclf_auprc', c['real']['auprc'], S_ND, B11, 'nested AUPRC')
        T.set(k, 'wot_nclf_null_auroc_q95', c['null_auroc_q95'], S_ND, B11, 'nested null (pseudo-boundaries) AUROC 95th pct')
        T.set(k, 'wot_nclf_null_auprc_q95', c['null_auprc_q95'], S_ND, B11, 'nested null AUPRC 95th pct')
        T.set(k, 'wot_nclf_n_null', c['n_null'], S_ND, B11, 'nested null sets')
        T.set(k, 'wot_nclf_p', c['p_auroc'], S_ND, B11, 'nested empirical p (AUROC)')
        T.set(k, 'wot_nclf_report_rule', c['report_rule_met'], S_ND, B11, 'report rule met (nested): real AUROC > null 95th percentile')
        T.set(k, 'wot_nclf_complete', c.get('complete'), S_ND, B11, 'all null sets finished')
        nonnested = (c.get('comparison_nonnested') or {}).get('real_auroc')
        if nonnested is not None and T.get(k, 'wot_clf_auroc') is not None and abs(nonnested - T.get(k, 'wot_clf_auroc')) > 1e-9:
            disc(f'{k}: non-nested AUROC quoted by the nested summary', nonnested, S_ND, T.get(k, 'wot_clf_auroc'),
                 f'heldout/wot/out/classifier_{cond}_tmm_groups.json', 'wot_clf_auroc (non-nested classifier file)')
else:
    PENDING.append(('11_wot', 'wot_nclf_* (fully nested classifier)',
                    'heldout/wot_classifier/RESULT.md not found at build time (job still running)'))

# MET-only fate enrichment, BMI-scVI vs scVI gateway sets (fate by representation)
S_24BA = 'fate_by_representation/out/a1_met_only_by_arm.csv'
S_24BV = 'fate_by_representation/out/verdict.json'
if exists(S_24BA) and exists(S_24BV):
    a24b = rd(S_24BA, 'fate by representation: MET-only A1 by arm')
    v24b = rd(S_24BV, 'fate by representation: verdict')
    for cond in ('serum', '2i'):
        k = (f'wot_{cond}', 'MET|IPS')
        sub = a24b[(a24b.condition == cond) & (a24b.variant == 'gate1') & (a24b.pool == 'own')].set_index('arm')
        for arm, nm in (('bmi', 'bmi'), ('scVI_seed0', 'scvi0'), ('scVI_seed1', 'scvi1'), ('scVI_seed2', 'scvi2')):
            if arm not in sub.index:
                continue
            r = sub.loc[arm]
            T.set(k, f'wot24b_{nm}_logOR', r.mh_log_or, S_24BA, B11,
                  f'fate by representation, primary: MET-only MH log-OR, top-decile F_iPSC, {arm} Gate 1 set vs same-library MET (own pool)')
            T.set(k, f'wot24b_{nm}_lo', r.mh_log_or_lo, S_24BA, B11)
            T.set(k, f'wot24b_{nm}_hi', r.mh_log_or_hi, S_24BA, B11)
        T.set(k, 'wot24b_verdict', v24b['primary_gate1_own_pool'][cond], S_24BV, B11, 'fate by representation: verdict, this condition')
        T.set(k, 'wot24b_overall', v24b['overall'], S_24BV, B11, 'fate by representation: overall verdict (both conditions)')
        a_, b_ = T.get(k, 'wot24b_bmi_logOR'), T.get(k, 'wot_A1_METonly_logOR')
        if a_ is not None and b_ is not None and abs(a_ - b_) > 1e-9:
            disc(f'{k}: MET-only log-OR, BMI set (fate by representation vs same-day)', a_, S_24BA, b_, S_A1LAB, 'both kept (different columns)')
else:
    PENDING.append(('11_wot', 'wot24b_*', 'fate_by_representation outputs not found'))

# ----------------------------------------------------------------------------------------------
# Block 12: comparators + benchmark
# CellRank (primary run per atlas, PRIMARY_RUN) and Slingshot/tradeSeq on the atlases (comparators/), the overlap of
# tradeSeq interior peaks with the held-out bell genes, and the WOT serum descriptive comparison of benchmark/run_wot.py.
# ----------------------------------------------------------------------------------------------
B12 = '12_comparators'
S_CR = 'comparators/cellrank_summary.csv'
S_TS = 'comparators/tradeseq_summary.csv'
S_OV = 'comparators/gene_overlap/overlap.csv'
cr = rd(S_CR, 'CellRank restricted to A and B')
ts = rd(S_TS, 'Slingshot + tradeSeq')
ov = rd(S_OV, 'tradeSeq interior peaks vs v2 lists')
PRIMARY_RUN = {'pancreas': 'pancreas__velocity', 'pancreas_e14': 'pancreas_e14__velocity',
               'gastrulation': 'gastrulation__velocity', 'kidney': 'kidney__pseudotime',
               'wot_serum': 'wot_serum__realtime', 'wot_2i': 'wot_2i__realtime'}
for _, r in cr.iterrows():
    k = (r['dataset'], r['pair'])
    if r['run'] != PRIMARY_RUN[r['dataset']]:
        continue
    T.set(k, 'cmp_cr_kernel', r['kernel'] + (f" ({r['velocity_mode']})" if isinstance(r['velocity_mode'], str) else ''),
          S_CR, B12, 'CellRank kernel (primary)')
    T.set(k, 'cmp_cr_jaccard', r['jaccard_primary'], S_CR, B12, 'Jaccard(top-|G| entropy cells, G), all transient cells')
    T.set(k, 'cmp_cr_recall', r['recall_of_G_primary'], S_CR, B12, 'recall of G, all transient cells')
    T.set(k, 'cmp_cr_recall_random', r['G_prevalence_in_pool_primary'], S_CR, B12, 'recall expected at random')
    T.set(k, 'cmp_cr_recall_AB', r['recall_of_G_AB_only'], S_CR, B12, 'recall of G, A/B-labelled transient cells')
    T.set(k, 'cmp_cr_recall_AB_random', r['G_prevalence_in_pool_AB_only'], S_CR, B12, 'recall expected at random (A/B pool)')
TAG = {}
for _, r in ts.iterrows():
    k = (r['dataset'], r['pair'])
    TAG[r['tag']] = k
    T.set(k, 'cmp_ts_n_interior_peak', r['n_interior_peak'], S_TS, B12, 'tradeSeq interior-peak genes (<= 1,000-cell subsample)')
# Kidney: the comparators' recomputation on the final strict-design lists replaces the kidney rows of overlap.csv when present
S_OVK = 'comparators/gene_overlap_strict/overlap_kidney_strict.csv'
ovk = rd(S_OVK, 'tradeSeq interior peaks vs strict kidney lists (recomputation)') if exists(S_OVK) else None
for _, r in ov[(ov.primary == True) & (ov.kind == 'bell')].iterrows():
    k = TAG.get(r['tag'])
    if k is None:
        continue
    if k[0] == 'kidney' and ovk is not None:
        continue
    T.set(k, 'cmp_ts_v2_list', r['list_type'], S_OV, B12, 'v2 bell list compared')
    T.set(k, 'cmp_ts_v2_bell_tested', r['n_v2_tested_by_tradeseq'], S_OV, B12, 'v2 bell genes tested by tradeSeq')
    T.set(k, 'cmp_ts_v2_bell_peak', r['n_v2_called_by_tradeseq'], S_OV, B12, 'of those, tradeSeq interior peaks')
    T.set(k, 'cmp_ts_v2_bell_share', r['frac_v2_called'], S_OV, B12, 'interior-peak share of v2 bell genes')
    T.set(k, 'cmp_ts_v2_bell_share_lo', r['frac_v2_called_lo'], S_OV, B12)
    T.set(k, 'cmp_ts_v2_bell_share_hi', r['frac_v2_called_hi'], S_OV, B12)
    path = r['path']
    if k[0] == 'kidney':
        strict = '/strict/' in path
        T.set(k, 'cmp_ts_kidney_list_is_strict', strict, S_OV, B12, 'kidney: list is the strict held-out frozen list')
        if not strict:
            Kb = T.get(k, 'ho_frozen_bell')
            disc(f'{k}: v2 bell list used by the comparators\' tradeSeq overlap', f"{r['n_v2']} bell (exploratory frozen-embedding list)",
                 f'{S_OV} -> {path}', f'{Kb} bell (strict design, final)', S_KDISC,
                 f'{S_OV} (as is; flagged in cmp_ts_kidney_list_is_strict)',
                 'the overlap was run before the kidney strict design was final; rerun the gene overlap on the strict lists',
                 kind='stale input')
if ovk is not None:
    for _, r in ovk[(ovk.primary == True) & (ovk.kind == 'bell') & (ovk.dataset == 'kidney')].iterrows():
        k = ('kidney', r['pair'])
        if k not in T.wide:
            continue  # pooled row
        T.set(k, 'cmp_ts_v2_list', r['v2_list'], S_OVK, B12, 'v2 bell list compared')
        T.set(k, 'cmp_ts_v2_bell_tested', r['n_v2_tested_by_tradeseq'], S_OVK, B12)
        T.set(k, 'cmp_ts_v2_bell_peak', r['n_v2_called_by_tradeseq'], S_OVK, B12)
        T.set(k, 'cmp_ts_v2_bell_share', r['frac_v2_called'], S_OVK, B12)
        T.set(k, 'cmp_ts_v2_bell_share_lo', r['frac_v2_called_lo'], S_OVK, B12)
        T.set(k, 'cmp_ts_v2_bell_share_hi', r['frac_v2_called_hi'], S_OVK, B12)
        T.set(k, 'cmp_ts_kidney_list_is_strict', '(strict)' in str(r['v2_list']), S_OVK, B12,
              'kidney: list is the strict held-out frozen list')
# benchmark, WOT serum; k6_status is 'interim' when benchmark/RESULT.md is marked INTERIM or RUNNING near its top
S_BENCHR = 'benchmark/RESULT.md'
S_BENCHT1 = 'benchmark/wot/t1_wot_summary.json'
S_BENCHG1 = 'benchmark/wot/g1_wot_summary.json'
bench_text = txt(S_BENCHR)
bench_status = 'interim' if re.search(r'INTERIM|RUNNING', bench_text[:600]) else 'final'
k = ('wot_serum', 'MET|IPS')
T.set(k, 'k6_status', bench_status, S_BENCHR, B12, 'benchmark RESULT status')
if exists(S_BENCHT1):
    t1 = rd(S_BENCHT1, 'benchmark WOT serum CellRank T1')
    for nm, key in (('IPSvsNonIPS', 'IPS_vs_nonIPS'), ('IPSvsStromal', 'IPS_vs_Stromal')):
        o = t1[key]['top66_vs_v2']
        T.set(k, f'k6_T1_{nm}_overlap', o['overlap'], S_BENCHT1, B12, f'benchmark T1 ({key}): top-66 entropy cells shared with the 66 v2 cells')
        T.set(k, f'k6_T1_{nm}_jaccard', o['jaccard'], S_BENCHT1, B12)
        T.set(k, f'k6_T1_{nm}_p', o['p_hypergeom'], S_BENCHT1, B12)
if exists(S_BENCHG1):
    g1 = rd(S_BENCHG1, 'benchmark WOT serum Slingshot/tradeSeq G1')
    o = g1['top66_vs_v2']
    T.set(k, 'k6_G1_overlap', o['overlap'], S_BENCHG1, B12, 'benchmark G1: top-66 pseudotime-window cells shared with v2 cells')
    T.set(k, 'k6_G1_jaccard', o['jaccard'], S_BENCHG1, B12)
    T.set(k, 'k6_G1_p', o['p_hypergeom'], S_BENCHG1, B12)
if bench_status != 'final':
    PENDING.append(('12_comparators / benchmark', 'C1-C3 verdict table (simulation, not per boundary); k6_* WOT serum columns are interim',
                    f'{S_BENCHR} status: RUNNING/INTERIM (file dated {mtime(S_BENCHR)})'))

# ----------------------------------------------------------------------------------------------
# Block 13: velocity flux (not reported)
# depth/flux.csv is written by the velocity-occupancy analysis, which is not part of this repository; the read is
# not optional. scorecard.py reads its flux input from a different path (depth/flux/flux.csv, optional).
# ----------------------------------------------------------------------------------------------
B13 = '13_flux'
S_FLUX = 'depth/flux.csv'
fl = rd(S_FLUX, 'velocity flux (withdrawn)')
for _, r in fl.iterrows():
    k = (r['dataset'], r['pair'])
    if r['kernel'] == 'comb':
        T.set(k, 'flux_E', r['enrichment'], S_FLUX, B13, 'flux enrichment, 0.8 velocity + 0.2 connectivity')
        T.set(k, 'flux_p_BH', r['primary_p_BH'], S_FLUX, B13, 'BH over 14, primary null')
        T.set(k, 'flux_omega_p_BH', r['omega_p_BH'], S_FLUX, B13, 'BH over 14, Omega null')
        T.set(k, 'flux_meets', r['meets_criterion_primary'], S_FLUX, B13, 'E > 1 and p_BH <= 0.05')
    else:
        T.set(k, 'flux_vel_E', r['enrichment'], S_FLUX, B13, 'velocity-only kernel enrichment')
        T.set(k, 'flux_vel_p_BH', r['primary_p_BH'], S_FLUX, B13, 'velocity-only, primary null p_BH')

# ----------------------------------------------------------------------------------------------
# Block 14: binarization threshold and depth (full-data designs)
# Interface test after retraining with tau_UMI 1 or 3 and at 50% or 25% depth, compared with the full-depth sets and
# with the seed band of tau_UMI 2 retrains (robustness/threshold_depth/).
# ----------------------------------------------------------------------------------------------
B14 = '14_threshold_depth'
S_26G = 'threshold_depth/gate1_metrics.csv'
S_26B = 'threshold_depth/band_summary.csv'
if exists(S_26G) and exists(S_26B):
    gm26 = rd(S_26G, 'threshold/depth: Gate 1 per arm (tau, depth, seed)')
    bs26 = rd(S_26B, 'threshold/depth: retraining band and within-band calls')
    for design, ds in (('pancreas_full', 'pancreas'), ('gastrulation', 'gastrulation'), ('wot_serum', 'wot_serum')):
        for bnd in sorted(set(gm26.loc[gm26.design == design, 'boundary'])):
            k = (ds, bnd)
            if k not in T.wide:
                continue
            sub = gm26[(gm26.design == design) & (gm26.boundary == bnd)].drop_duplicates('arm').set_index('arm')
            bb = bs26[(bs26.design == design) & (bs26.boundary == bnd)]
            if len(bb):
                bb = bb.iloc[0]
                T.set(k, 'thr_band_gw_min', bb.band_gw_ref_min, S_26B, B14, 'seed band (tau 2 retrains): gateway-set Jaccard with the frozen set, min')
                T.set(k, 'thr_band_gw_max', bb.band_gw_ref_max, S_26B, B14, 'seed band, max')
                T.set(k, 'thr_band_C_min', bb.band_C_ref_min, S_26B, B14, 'seed band: contact-set Jaccard with the frozen set, min')
                T.set(k, 'thr_band_C_max', bb.band_C_ref_max, S_26B, B14, 'seed band (contact set), max')
                for arm in ('tau1', 'tau3', 'ds25'):
                    T.set(k, f'thr_{arm}_gw_within', bb[f'{arm}_gw_within'], S_26B, B14, f'{arm}: gateway Jaccard within the seed band')
            for arm, lab in (('tau1', 'tau_UMI 1'), ('tau3', 'tau_UMI 3'), ('ds50', '50% depth'), ('ds25', '25% depth')):
                if arm not in sub.index:
                    continue
                r = sub.loc[arm]
                T.set(k, f'thr_{arm}_pass', r.passed, S_26G, B14, f'{lab}: locked Gate 1 passes')
                T.set(k, f'thr_{arm}_J_gw', r.J_gw_ref, S_26G, B14, f'{lab}: gateway-set Jaccard with the frozen set')
                T.set(k, f'thr_{arm}_J_C', r.J_C_ref, S_26G, B14, f'{lab}: contact-set Jaccard with the frozen set')
else:
    PENDING.append(('14_threshold_depth', 'thr_*', 'threshold_depth outputs not found'))

# ----------------------------------------------------------------------------------------------
# Block 15: enrichment of the gene lists (result table R6)
# Mapped: kidney held-out animal design, pancreas E15.5 -> E14.5, pancreas count split, gastrulation, WOT count split
# and serum -> 2i/LIF tables.
# Not mapped: WOT power_fulldepth (same-data, exploratory), the earlier kidney tables (exploratory), earlier
# diagnostics, label-sensitivity reference tables.
# ----------------------------------------------------------------------------------------------
B15 = '15_enrichment'
S_ENR = 'enrichment/enrichment_summary.csv'
S_ENRA = 'enrichment/enrichment_all.csv.gz'


def enr_map(src):
    """Map an enrichment source path to ((dataset, pair), role) with role 'discovery', 'confirmation' (replication
    unit) or 'split' (count-split test part); None for sources that are not mapped."""
    m = re.search(r'kidney/strict/gate2_tmm_groups/(disc|conf)_genetest_(.+?)__(.+)\.csv\.gz$', src)
    if m:
        return ('kidney', f'{m.group(2)}|{m.group(3)}'), ('discovery' if m.group(1) == 'disc' else 'confirmation')
    m = re.search(r'pancreas_e15_to_e14/gate2_tmm_groups/(e15|e14)_genetest_(.+?)__(.+)\.csv\.gz$', src)
    if m:
        def un(s):
            return s.replace('_', ' ')
        return (('pancreas' if m.group(1) == 'e15' else 'pancreas_e14'), f'{un(m.group(2))}|{un(m.group(3))}'), \
            ('discovery' if m.group(1) == 'e15' else 'confirmation')
    m = re.search(r'nulls/atlases/pancreas/(pancreas|pancreas_e14)/gate2_tmm_groups/testfold_genetest_(.+?)__(.+)\.csv\.gz$', src)
    if m:
        return (m.group(1), f"{m.group(2).replace('_', ' ')}|{m.group(3).replace('_', ' ')}"), 'split'
    m = re.search(r'gastrulation/out/run_offset_tmm_groups/(discovery|confirmation)/de_([A-Z_]+)\.csv\.gz$', src)
    if m:
        return ('gastrulation', GCODE[m.group(2)]), m.group(1)
    if src.endswith('wot/out/v2_serum_genes_glmgampoi_tmm_groups.csv.gz'):
        return ('wot_serum', 'MET|IPS'), 'split'
    if src.endswith('wot/out/v2_2i_genes_glmgampoi_tmm_groups.csv.gz'):
        return ('wot_2i', 'MET|IPS'), 'split'
    if src.endswith('wot/out/ii_tmm_groups/genes_2i_fulldepth_retrain_2i.csv.gz'):
        return ('wot_serum', 'MET|IPS'), 'confirmation'
    return None


ENR_ROLE = {'discovery': 'frozen discovery list (discovery unit)', 'confirmation': 'confirmation-unit table (only frozen genes held out)',
            'split': 'count-split test fold'}
if exists(S_ENR) and exists(S_ENRA):
    es = rd(S_ENR, 'enrichment summary (Table S6)')
    ea = rd(S_ENRA, 'enrichment, all term tests')
    ea = ea[ea.q < 0.05]
    for src, gsub in es.groupby('source', sort=False):
        mp = enr_map(src)
        if mp is None:
            continue
        k, role = mp
        if k not in T.wide:
            continue
        T.set(k, f'enr_{role}_source', src, S_ENR, B15, f'enrichment source table ({ENR_ROLE[role]})')
        for lst in ('bell', 'valley'):
            s_ = gsub[gsub['list'] == lst]
            tested = s_[s_.status == 'tested']
            nsig = int(tested.n_sig_q05.sum()) if len(tested) else None  # None = list < 5 genes (not tested)
            T.set(k, f'enr_{role}_{lst}_nsig', nsig, S_ENR, B15,
                  f'{lst} list: terms at BH q < 0.05 summed over the 4 pinned libraries (empty = list < 5 genes)')
        top = ea[(ea.source == src) & (ea['list'] == 'bell')].sort_values(['p', 'term'])
        T.set(k, f'enr_{role}_bell_top', f"{top.iloc[0].term} ({top.iloc[0].library}; k {int(top.iloc[0].k)}, q {top.iloc[0].q:.1g})"
              if len(top) else None, S_ENRA, B15, 'bell list: smallest-p term among q < 0.05 (any library)')
else:
    PENDING.append(('15_enrichment', 'enr_*', 'enrichment outputs not found'))

# ----------------------------------------------------------------------------------------------
# Analysis-level inputs (not per boundary): simulations, PBMC graphs (earlier all-cell HVG run), information flow,
# enrichment coverage [shown in master_table.md section "Analysis-level results"]
# ----------------------------------------------------------------------------------------------
STEPLEVEL = {}
S_21N = 'simulations/summary_nulls.csv'
if exists(S_21N):
    STEPLEVEL['simulations'] = rd(S_21N, 'simulation null scenarios (false programs per arm)')
S_25BV = 'pbmc_graphs_allcell_hvg/verdict.json'
if exists(S_25BV):
    STEPLEVEL['pbmc_graphs'] = rd(S_25BV, 'PBMC graph comparison verdicts (superseded)')
S_IFT = 'labels/infoflow_table.csv'
if exists(S_IFT):
    STEPLEVEL['infoflow'] = rd(S_IFT, 'information-flow table (Table S5)')
if exists(S_ENR):
    STEPLEVEL['enrichment'] = es

# ----------------------------------------------------------------------------------------------
# RESULT-vs-CSV and document checks (regex on RESULT text; disappear automatically once fixed)
# These compare numbers quoted in the RESULT.md run summaries of the analyses with the stored tables; they write
# discrepancy records only and change no table value.
# ----------------------------------------------------------------------------------------------
def result_claim(rel, pattern, claimed, actual, actual_src, item, note=''):
    """If ``pattern`` occurs in the text file ``rel`` and ``claimed`` differs from ``actual``, record a discrepancy."""
    t = txt(rel)
    if re.search(pattern, t):
        if str(claimed) != str(actual):
            disc(item, claimed, f'{rel} (text)', actual, actual_src, actual_src, note, kind='RESULT vs CSV')


prim = dblr[dblr.variant == 'primary']
n_valid = int(prim.spikein_passes_90pct_check.sum())
fmax = float(prim.bound_reported_outward.max())
loc8 = prim[prim.localized == True]
S_31R = 'doublets/RESULT.md'
result_claim(S_31R, r'at most 9%', 0.09, f'{fmax:.2f}', S_DBLR, 'doublet bound: maximum reported (outward) limit over 23 boundaries')
result_claim(S_31R, r'reported outward limit 23/23 pass', '23/23', f'{n_valid}/23', S_DBLR,
             'doublet bound: boundaries meeting the coverage check with the outward limit')
result_claim(S_31R, r'the limits are 1–9%', '1–9%',
             f"{int(round(loc8.bound_reported_outward.min()*100))}–{int(round(loc8.bound_reported_outward.max()*100))}%",
             S_DBLR, 'doublet bound range, 8 localized interfaces')
n_valid_pre = int(dblf[dblf.variant == 'primary'].spikein_validated.sum())
result_claim(S_31R, r'\(as [a-z-]+\) 18/23 pass', '18/23', f'{n_valid_pre}/23', S_DBLF,
             'doublet bound: coverage check under the original inward definition')
# localization rounding of WOT serum p_BH
wsp = float(loc[(loc.dataset == 'wot_serum')].p_BH.iloc[0])
t13 = txt('nulls/atlases/RESULT.md')
if re.search(r'WOT serum \| MET\\\|IPS \| 0\.018 \| 160 \(1\.0\) \| 0\.287 \| 0\.620 \| 0\.002 \| 0\.012', t13):
    disc('WOT serum localization p_BH (printed)', '0.012', 'nulls/atlases/RESULT.md (localization table)',
         '0.011', S_SC + ' (localization text)', f'{wsp} ({S_LOC})',
         f'stored value {wsp}; the two documents round it differently (half-up vs binary float)', kind='rounding')
# WOT held-out status
t14w = txt('heldout/wot/RESULT.md')
if 'IN PROGRESS' in t14w[:600] or '[[pending]]' in t14w:
    disc('WOT held-out RESULT status', 'IN PROGRESS (05:00); [[pending]] power diagnostic', 'heldout/wot/RESULT.md',
         'classifier, replication and coherence JSONs complete', 'heldout/wot/out/*.json', 'JSON values',
         'the numbers in the RESULT match the JSONs; only the status line and the power-diagnostic slot are stale',
         kind='stale status')
# count-split text in the scorecard vs the gene-call file
for k, r in SC.items():
    v = r['heldout_genes_value'] if isinstance(r['heldout_genes_value'], str) else ''
    m = re.search(r'count-split test fold: (\d+) bell, (\d+) valley', v)
    if m and k[0].startswith('pancreas'):
        b, vv = T.get(k, 'ho_split_bell'), T.get(k, 'ho_split_valley')
        if (int(m.group(1)), int(m.group(2))) != (b, vv):
            disc(f'{k}: count-split calls', f'{m.group(1)} bell, {m.group(2)} valley', S_SC, f'{b} bell, {vv} valley',
                 S_PCALLS, S_PCALLS)
# localization text in the scorecard vs localization.csv
for k, r in SC.items():
    v = r['localized_value'] if isinstance(r['localized_value'], str) else ''
    m = re.search(r'p=([\d.]+); p_BH=([\d.]+)', v)
    if m:
        p_, q_ = float(m.group(1)), float(m.group(2))
        if abs(p_ - T.get(k, 'loc_p')) > 0.00051 or abs(q_ - T.get(k, 'loc_p_BH')) > 0.00051:
            disc(f'{k}: localization p/p_BH text', v, S_SC, (T.get(k, 'loc_p'), T.get(k, 'loc_p_BH')), S_LOC, S_LOC)
# depth RESULT ranges
e = dtab.copy()
deeper = e[['med_umi_Aflank', 'med_umi_Bflank']].max(axis=1)
g_over_deeper = (e.med_umi_G / deeper)
dbl_over_deeper = (e.dbl_summed_median_umi / deeper)
g_over_dbl = (e.med_umi_G / e.dbl_summed_median_umi)
S_30R = 'depth/RESULT.md'
result_claim(S_30R, r'at most 1\.10× the deeper flank', '<= 1.10', f'<= {g_over_deeper.max():.2f}', S_DEPTH,
             'gateway median UMI / deeper flank (max over 23)')
result_claim(S_30R, r'1\.40–2\.04× the deeper flank', '1.40–2.04', f'{dbl_over_deeper.min():.2f}–{dbl_over_deeper.max():.2f}',
             S_DEPTH, 'simulated doublet median UMI / deeper flank (range)')
result_claim(S_30R, r'0\.26–0\.62× the simulated-doublet median', '0.26–0.62', f'{g_over_dbl.min():.2f}–{g_over_dbl.max():.2f}',
             S_DEPTH, 'gateway median UMI / simulated-doublet median (range)')
result_claim(S_30R, r'0\.42–1\.10× the deeper flank', '0.42–1.10', f'{g_over_deeper.min():.2f}–{g_over_deeper.max():.2f}',
             S_DEPTH, 'gateway median UMI / deeper flank (range)')

# ----------------------------------------------------------------------------------------------
# Status of inputs at build time (file dates and completion markers of the RESULT.md files), listed at the top of
# master_table.md
# ----------------------------------------------------------------------------------------------
STATUS = []
t31 = txt(S_31R)
if os.path.getmtime(P(S_31R)) < os.path.getmtime(P(S_DBLR)) or 'outward' not in t31:
    STATUS.append(f'doublets RESULT.md ({mtime(S_31R)}) predates the outward-rounded bound file ({mtime(S_DBLR)}) or does not '
                  'mention it: the table uses the outward-rounded CSV.')
else:
    STATUS.append(f'doublets RESULT.md ({mtime(S_31R)}) mentions the outward-rounded bound; CSV {mtime(S_DBLR)}.')
S_32R = 'fate_vs_daynull/RESULT.md'
if exists(S_32R):
    t32 = txt(S_32R)
    STATUS.append(f"fate_vs_daynull RESULT.md ({mtime(S_32R)}): status '{'Done' if '**Done.**' in t32 else 'not done'}'.")
else:
    STATUS.append('fate_vs_daynull RESULT.md not found.')
    PENDING.append(('11_wot', 'wot32_*', 'fate_vs_daynull RESULT.md not found'))
STATUS.append(f'benchmark RESULT.md ({mtime(S_BENCHR)}): {bench_status}.')
_wot24 = ((lc24.unit == 'wot_serum_train') & (lc24.comparison == 'BMI vs scVI')).any()
STATUS.append(f"scVI-vs-BMI-scVI Gate 2 list comparison ({mtime(S_24G2)}): WOT serum row {'filled' if _wot24 else 'pending (scVI-seed-42 gene test not finished)'}.")
STATUS.append(f"nested classifier: {'done (RESULT.md ' + mtime(S_NCR) + ')' if NC_DONE else 'running (no RESULT.md); wot_nclf_* pending'}.")
STATUS.append(f"comparators, kidney tradeSeq overlap: {'strict-design lists (' + S_OVK + ', ' + mtime(S_OVK) + ')' if ovk is not None else 'exploratory lists (strict recomputation not found)'}.")
for _lab, _rel in (('fate by representation', 'fate_by_representation/RESULT.md'), ('PBMC graphs (superseded)', 'pbmc_graphs_allcell_hvg/RESULT.md'),
                   ('threshold and depth', 'threshold_depth/RESULT.md'), ('simulations', 'simulations/RESULT.md'),
                   ('information flow', S_IFT), ('enrichment', S_ENR)):
    STATUS.append(f'{_lab}: {_rel} ({mtime(_rel)}).' if exists(_rel) else f'{_lab}: {_rel} not found.')

# ----------------------------------------------------------------------------------------------
# Write outputs
# master_table.csv (wide; rows in boundaries27 order, columns in the order they were first set),
# master_table_long.csv, master_table_columns.csv (columns without a description get a generic one from their
# suffix) and discrepancies_auto.csv
# ----------------------------------------------------------------------------------------------
wide = pd.DataFrame([dict(dataset=k[0], pair=k[1], **T.wide[k]) for k in KEYS])
cols = ['dataset', 'pair'] + T.cols
wide = wide.reindex(columns=cols)
wide.to_csv(os.path.join(OUT, 'master_table.csv'), index=False)
long = pd.DataFrame(list(T.long.values()))
long['_o'] = long.apply(lambda r: (KEYS.index((r.dataset, r.pair)), T.cols.index(r.metric)), axis=1)
long = long.sort_values('_o').drop(columns='_o')
long.to_csv(os.path.join(OUT, 'master_table_long.csv'), index=False)
for c in T.cols:
    if not T.colinfo[c]['description']:
        base = re.sub(r'_(lo|hi|jaccard|p)$', '', c)
        T.colinfo[c]['description'] = (
            f'95% CI low of {base}' if c.endswith('_lo') else f'95% CI high of {base}' if c.endswith('_hi') else
            f'Jaccard ({base})' if c.endswith('_jaccard') else f'hypergeometric p ({base})' if c.endswith('_p') else
            'q <= 0.05 in the sensitivity BH' if c.startswith('bt_sig_BH') else '')
pd.DataFrame([dict(column=c, **T.colinfo[c]) for c in T.cols]).to_csv(os.path.join(OUT, 'master_table_columns.csv'), index=False)
auto = pd.DataFrame(AUTO_DISC)
auto.to_csv(os.path.join(OUT, 'discrepancies_auto.csv'), index=False)

# ----------------------------------------------------------------------------------------------
# Markdown helpers
# ----------------------------------------------------------------------------------------------
def f(v, nd=2, pct=False):
    """Format a value for master_table.md: missing -> '—', bool -> yes/no, ints with thousands separators, floats
    with ``nd`` decimals (small values in significant digits), ``pct`` for percentages."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return '—'
    if isinstance(v, bool):
        return 'yes' if v else 'no'
    if isinstance(v, (int, np.integer)):
        return f'{v:,}'
    if isinstance(v, float):
        if math.isinf(v):
            return '∞' if v > 0 else '−∞'
        if pct:
            return f'{100*v:.0f}%'
        if v != 0 and abs(v) < 10 ** (-nd):
            return f'{v:.2g}' if abs(v) >= 1e-4 else f'{v:.0e}'
        if nd == 0:
            return f'{v:,.0f}'
        return f'{v:.{nd}f}'
    return str(v)


def ci(v, lo, hi, nd=2):
    if v is None:
        return '—'
    return f'{f(v, nd)} [{f(lo, nd)}, {f(hi, nd)}]'


def md_table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    for r in rows:
        out.append('| ' + ' | '.join(str(x).replace('|', '\\|') if not str(x).startswith('`') else str(x) for x in r) + ' |')
    return '\n'.join(out)


def esc(s):
    return s.replace('|', '\\|')


g = lambda k, c: T.get(k, c)
cats = pd.Series([g(k, 'category') for k in KEYS]).value_counts().to_dict()
named = [k for k in fam if g(k, 'bt_named_program')]
sig23 = [k for k in fam if g(k, 'bt_sig_BH23')]
sigS = [k for k in fam if g(k, f'bt_sig_BH{M_SENS}_sens')]
untest = [k for k in fam if not g(k, 'bt_bh_status').startswith('tested')]
now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')


def name(k):
    return f"{ATLAS[k[0]]} {g(k, 'pair_short')}"


def flags(k):
    """Third-state flags of boundary ``k`` (full data, selection set, replication-unit set) and its category."""
    fl_ = []
    where = []
    if g(k, 'g1_third_state'):
        where.append('full data')
    if g(k, 'bt_flag_selection_set'):
        where.append('selection set')
    if g(k, 'bt_flag_confirmation_set'):
        where.append('confirmation set')
    if where:
        fl_.append('third-state (' + ', '.join(where) + ')')
    fl_.append(g(k, 'category'))
    return '; '.join(fl_)


# ---------------------------- master_table.md -------------------------------------------------
# Readable summary for checking the table: categories, family BH, per-atlas sub-tables, WOT, labels, comparators,
# representation, threshold/depth, enrichment, analysis-level results and pending columns. Not used by other scripts.
L = []
L.append('# Master table: 27 historical boundaries\n')
L.append(f'Generated {now} by `build_table.py` (aggregation only). Full table: `master_table.csv` '
         f'({len(T.cols)} columns; descriptions and sources in `master_table_columns.csv`); long form with the source file '
         'of every value: `master_table_long.csv`. Discrepancies: `discrepancies.md`.\n')
L.append('**Input status at build time.**')
for s in STATUS:
    L.append(f'- {s}')
L.append('')
L.append('## 1. Boundary categories\n')
L.append(md_table(['Category', 'Boundaries', 'Which'],
                  [[c, cats.get(c, 0), ', '.join(name(k) for k in KEYS if g(k, 'category') == c)]
                   for c in ['localized interface', 'broad overlap zone', 'no interface']]))
L.append('')
L.append('## 2. Family-wide boundary-level test (m = 23; BH computed here)\n')
L.append(f'p = raw boundary p from `nulls/*/boundary_pvalues.csv`. q₂₃ = BH over all 23 (untestable or '
         f'resolution-limited members at p = 1). q₍{M_SENS}₎ = sensitivity BH over the {M_SENS} members with a valid '
         '999-null p. Named program = q₂₃ ≤ 0.05 and ≥ 1 glmGamPoi gene call (test-fold calls for count splits; '
         'glmGamPoi-confirmed frozen genes for held-out units).\n')
rows = []
for k in sorted(fam, key=lambda k: (g(k, 'bt_p_for_BH'), KEYS.index(k))):
    rows.append([ATLAS[k[0]], g(k, 'pair_short'), f(g(k, 'bt_T_obs')), f(g(k, 'bt_T_glm')), f(g(k, 'bt_n_null')),
                 f(g(k, 'bt_p_raw'), 3), f(g(k, 'bt_q_BH23'), 3), f(g(k, f'bt_q_BH{M_SENS}_sens'), 3),
                 '**yes**' if g(k, 'bt_named_program') else 'no', flags(k)])
L.append(md_table(['Atlas', 'Pair', 'T (score)', 'glmGamPoi', 'n_null', 'p', 'q₂₃', f'q₍{M_SENS}₎', 'Named program',
                   'Flags / category'], rows))
L.append('')
L.append('Members entered at p = 1 in the primary BH: ' +
         '; '.join(f"{name(k)} ({g(k, 'bt_bh_status').split(':')[0]})" for k in untest) + '.\n')

# per-atlas sub-tables
L.append('## 3. Per-atlas sub-tables\n')
L.append('Columns (a), existence evidence: Gate 1 gateway cells (historical fixed count) and J; contact ratio with '
         'localization q (primary rule) and calls at resolution 0.5 / 2.0; recurrence in an independent unit; '
         'doublet bound f_U (outward-rounded; ✓ = spike-in validated); median UMI gateway / A / B / simulated doublets; '
         'scVI Gate 1 seeds passing and BMI–scVI gateway Jaccard.\n')
L.append('Columns (b), program evidence: held-out bell genes confirmed / frozen with rate [95% CI] and matched-null q99; '
         'count-split test-fold calls (bell/valley); boundary p and q₂₃; named program; flux enrichment (q).\n')
for ds in ['wot_serum', 'wot_2i', 'pancreas', 'pancreas_e14', 'gastrulation', 'kidney']:
    ks = [k for k in KEYS if k[0] == ds]
    if ds == 'wot_2i':
        continue
    dss = [ds] if not ds.startswith('wot') else ['wot_serum', 'wot_2i']
    ks = [k for k in KEYS if k[0] in dss]
    L.append(f"### {'WOT (serum, 2i)' if ds.startswith('wot') else ATLAS[ds]}\n")
    ra, rb = [], []
    for k in ks:
        nm = (ATLAS[k[0]].replace('WOT ', '') + ' ' if ds.startswith('wot') else '') + g(k, 'pair_short')
        g1 = f"{f(g(k, 'g1_n_gateway'))} ({f(g(k, 'g1_hist_n_gateway'))}); J {f(g(k, 'g1_J'))}" + (' †' if g(k, 'g1_third_state') else '')
        if not g(k, 'g1_pass'):
            ra.append([nm, f"fails; J {f(g(k, 'g1_J'))}", '—', '—', '—', '—', f"{f(g(k, 'rep_scvi_n_pass'))}/3; —"])
            rb.append([nm, '—', '—', '—', '—', '—', '—'])
            continue
        locs_ = f"{f(g(k, 'loc_contact_ratio'), 3)}; q {f(g(k, 'loc_p_BH'), 3)} ({'**loc.**' if g(k, 'loc_localized') else 'broad'}); " \
                f"{'L' if g(k, 'loc_r05_localized') else 'b'}/{'L' if g(k, 'loc_r20_localized') else 'b'}"
        rec_ = f"{g(k, 'e3_result')}" + (f" ({g(k, 'e3_unit')})" if g(k, 'e3_unit') else '')
        dbl = f"{f(g(k, 'dbl_fU'))}{' ✓' if g(k, 'dbl_validated') else ' ✗'}"
        dep = f"{f(g(k, 'depth_umi_G'), 0)} / {f(g(k, 'depth_umi_A'), 0)} / {f(g(k, 'depth_umi_B'), 0)} / {f(g(k, 'depth_umi_dbl'), 0)}" \
              f" ({'strict ✓' if g(k, 'depth_E4b_strict') else 'strict ✗'}{'' if g(k, 'depth_E4b_IUT') else ', IUT ✗'})"
        rep = f"{f(g(k, 'rep_scvi_n_pass'))}/3; {f(g(k, 'rep_jacc_bmi_scvi'))}"
        ra.append([nm, g1, locs_, rec_, dbl, dep, rep])
        if g(k, 'ho_frozen_bell') is not None and g(k, 'ho_confirmed_bell') is not None:
            ho = f"{f(g(k, 'ho_confirmed_bell'))}/{f(g(k, 'ho_frozen_bell'))}: {ci(g(k, 'ho_rate_bell'), g(k, 'ho_rate_bell_lo'), g(k, 'ho_rate_bell_hi'))}; q99 {f(g(k, 'ho_null_q99_bell'))}" \
                 + (' ✓' if g(k, 'ho_pass_P') else ' ✗')
        elif g(k, 'ho_note'):
            ho = g(k, 'ho_note')
        else:
            ho = '—'
        sp = f"{f(g(k, 'ho_split_bell'))}/{f(g(k, 'ho_split_valley'))}" if g(k, 'ho_split_bell') is not None else '—'
        bt = f"{f(g(k, 'bt_p_raw'), 3)} / {f(g(k, 'bt_q_BH23'), 3)}" + (' (res.-lim.)' if g(k, 'bt_resolution_limited') else '')
        nmd = '**yes**' if g(k, 'bt_named_program') else 'no'
        flx = f"{f(g(k, 'flux_E'))} (q {f(g(k, 'flux_p_BH'), 3)})" if g(k, 'flux_E') is not None else 'n/a'
        unit = g(k, 'ho_unit') or '—'
        rb.append([nm, ho, esc(unit), sp, bt, nmd, flx])
    L.append(md_table(['Pair', 'Gate 1: n_G (hist.); J', 'Contact ratio; loc. q (call); res. 0.5/2.0',
                       'Recurrence (unit)', 'Doublet f_U', 'UMI G / A / B / dbl', 'scVI pass; Jaccard'], ra))
    L.append('')
    L.append(md_table(['Pair', 'Held-out bell: conf./frozen, rate [CI]; q99', 'Confirmation unit', 'Split calls b/v',
                       'Boundary p / q₂₃', 'Named', 'Flux E (q)'], rb))
    L.append('\n† third-state flag (full data). res. 0.5/2.0: L = localized, b = broad at that fixed resolution.\n')

# WOT extras
L.append('## 4. WOT extras\n')
rows = []
for cond in ('serum', '2i'):
    k = (f'wot_{cond}', 'MET|IPS')
    rows.append([cond,
                 ci(g(k, 'wot_A1_logOR'), g(k, 'wot_A1_lo'), g(k, 'wot_A1_hi')),
                 ci(g(k, 'wot_A1_adj_logOR'), g(k, 'wot_A1_adj_lo'), g(k, 'wot_A1_adj_hi')),
                 ci(g(k, 'wot_A2_pluri_diff'), g(k, 'wot_A2_lo'), g(k, 'wot_A2_hi'), 3),
                 f"{f(g(k, 'wot_clf_auroc'), 3)} / {f(g(k, 'wot_clf_auprc'), 3)} (null q95 {f(g(k, 'wot_clf_null_auroc_q95'), 3)} / {f(g(k, 'wot_clf_null_auprc_q95'), 3)})",
                 (f"{ci(g(k, 'wot32_real_METonly_logOR'), g(k, 'wot32_real_lo'), g(k, 'wot32_real_hi'))}; null(d) q95 "
                  f"{f(g(k, 'wot32_nullD_q95'))}, p {f(g(k, 'wot32_nullD_p'), 3)} ({g(k, 'wot32_status')})"
                  if g(k, 'wot32_real_METonly_logOR') is not None else 'pending'),
                 f"MET {ci(g(k, 'wot_D2_vsMET'), g(k, 'wot_D2_vsMET_lo'), g(k, 'wot_D2_vsMET_hi'), 3)}; IPS {ci(g(k, 'wot_D2_vsIPS'), g(k, 'wot_D2_vsIPS_lo'), g(k, 'wot_D2_vsIPS_hi'), 3)}"])
L.append(md_table(['Condition', 'A1 same-day fate log-OR (primary)', 'A1 adjusted (post hoc)', 'A2 held-out pluripotency Δ',
                   'Classifier AUROC / AUPRC (non-nested)', 'MET-only log-OR vs day-structured null (d)', 'Serum 18-gene module (test fold; withdrawn)'], rows))
L.append('\nDay-null verdict: ' + str(g(('wot_serum', 'MET|IPS'), 'wot32_verdict')) + '. Serum module: 2i row = confirmatory test; serum row = descriptive (genes discovered on serum); withdrawn, not reported.\n')

# labels
L.append('## 5. Label sensitivity (focal boundaries, 10% flips)\n')
rows = []
for k in KEYS:
    if g(k, 'lab_focal'):
        rows.append([name(k), ci(g(k, 'lab_jaccard'), g(k, 'lab_jaccard_lo'), g(k, 'lab_jaccard_hi')), g(k, 'lab_gate1_pass'),
                     f(g(k, 'lab_meets_P')), f(g(k, 'lab_jaccard_trainfold')), g(k, 'lab_leiden_r1_pass')])
L.append(md_table(['Boundary', 'Jaccard [95% CI]', 'Gate 1 passes', 'Criterion met', 'Jaccard, training-fold latent',
                   'Leiden r1 passes'], rows))
L.append('')

# comparators
L.append('## 6. Comparators (descriptive)\n')
rows = []
for k in fam:
    tsr = (f"{f(g(k, 'cmp_ts_v2_bell_peak'))}/{f(g(k, 'cmp_ts_v2_bell_tested'))}" +
           (f" ({f(g(k, 'cmp_ts_v2_bell_share'))})" if g(k, 'cmp_ts_v2_bell_share') is not None else '')
           if g(k, 'cmp_ts_v2_bell_tested') is not None else '—')
    if k[0] == 'kidney' and g(k, 'cmp_ts_kidney_list_is_strict') is False:
        tsr += ' ‡'
    rows.append([name(k), g(k, 'cmp_cr_kernel'), f(g(k, 'cmp_cr_jaccard')),
                 f"{f(g(k, 'cmp_cr_recall'))} ({f(g(k, 'cmp_cr_recall_random'))})",
                 f"{f(g(k, 'cmp_cr_recall_AB'))} ({f(g(k, 'cmp_cr_recall_AB_random'))})", tsr, f(g(k, 'cmp_ts_n_interior_peak'))])
L.append(md_table(['Boundary', 'CellRank kernel', 'Jaccard (all transient)', 'Recall (random)', 'Recall A/B pool (random)',
                   'tradeSeq interior peaks / v2 bell genes', 'tradeSeq interior peaks (total)'], rows))
if any(g(k, 'cmp_ts_kidney_list_is_strict') is False for k in KEYS if k[0] == 'kidney'):
    L.append('\n‡ kidney: the comparators used the exploratory frozen-embedding discovery list, not the strict held-out list (see discrepancies.md).\n')
else:
    L.append('\nKidney rows: held-out confirmed bell genes of the strict design (`comparators/gene_overlap_strict/`).\n')
k = ('wot_serum', 'MET|IPS')
L.append(f"Benchmark (WOT serum, {g(k, 'k6_status')}): CellRank real-time top-66 entropy cells share "
         f"{f(g(k, 'k6_T1_IPSvsNonIPS_overlap'))} cells with the 66 v2 cells (IPS vs non-IPS) and "
         f"{f(g(k, 'k6_T1_IPSvsStromal_overlap'))} (IPS vs Stromal; Jaccard {f(g(k, 'k6_T1_IPSvsStromal_jaccard'), 3)}); "
         f"Slingshot/tradeSeq top-66 window shares {f(g(k, 'k6_G1_overlap'))} (Jaccard {f(g(k, 'k6_G1_jaccard'), 3)}).\n")

L.append('## 7. Representation (Gate 2 by representation; fate by representation; nested classifier)\n')
rows = []
for k in KEYS:
    if g(k, 'rep_g2_design') is None:
        continue
    rows.append([name(k), g(k, 'rep_g2_design'), f"{f(g(k, 'rep_g2_bell_bmi'))} / {f(g(k, 'rep_g2_bell_scvi'))}",
                 f"{f(g(k, 'rep_g2_bell_both'))}: {ci(g(k, 'rep_g2_bell_recovery'), g(k, 'rep_g2_bell_recovery_lo'), g(k, 'rep_g2_bell_recovery_hi'))}",
                 f"{f(g(k, 'rep_g2_valley_bmi'))} / {f(g(k, 'rep_g2_valley_scvi'))}", f(g(k, 'rep_g2_sign_agree')),
                 g(k, 'rep_g2_reading'),
                 (f"{f(g(k, 'rep_g2_conf_rate_bmi'))} / {f(g(k, 'rep_g2_conf_rate_scvi'))}; Δ {ci(g(k, 'rep_g2_conf_diff'), g(k, 'rep_g2_conf_diff_lo'), g(k, 'rep_g2_conf_diff_hi'))}"
                  if g(k, 'rep_g2_conf_rate_bmi') is not None else '—')])
L.append(md_table(['Boundary', 'Design', 'Bell BMI / scVI s42', 'Shared: BMI bells recovered [CI]', 'Valley BMI / scVI',
                   'Sign agreement', 'Reading', 'Held-out replication BMI / scVI; Δ [CI]'], rows))
if not _wot24:
    L.append('\nWOT serum row pending: the scVI-seed-42 gene test had not finished at build time.')
L.append('')
rows = []
for cond in ('serum', '2i'):
    k = (f'wot_{cond}', 'MET|IPS')
    if g(k, 'wot24b_verdict') is not None:
        rows.append([cond, ci(g(k, 'wot24b_bmi_logOR'), g(k, 'wot24b_bmi_lo'), g(k, 'wot24b_bmi_hi')),
                     '; '.join(ci(g(k, f'wot24b_scvi{s}_logOR'), g(k, f'wot24b_scvi{s}_lo'), g(k, f'wot24b_scvi{s}_hi'))
                               for s in (0, 1, 2)), g(k, 'wot24b_verdict')])
if rows:
    L.append(md_table(['Condition', 'MET-only log-OR, BMI set', 'scVI seeds 0; 1; 2', 'Verdict'], rows))
    L.append(f"\nFate by representation, overall: {g(('wot_serum', 'MET|IPS'), 'wot24b_overall')}.\n")
rows = []
for cond in ('serum', '2i'):
    k = (f'wot_{cond}', 'MET|IPS')
    rows.append([cond, f"{f(g(k, 'wot_clf_auroc'), 3)} (null q95 {f(g(k, 'wot_clf_null_auroc_q95'), 3)})",
                 (f"{f(g(k, 'wot_nclf_auroc'), 3)} / {f(g(k, 'wot_nclf_auprc'), 3)} (null q95 {f(g(k, 'wot_nclf_null_auroc_q95'), 3)} / "
                  f"{f(g(k, 'wot_nclf_null_auprc_q95'), 3)}; p {f(g(k, 'wot_nclf_p'), 3)}; rule met {f(g(k, 'wot_nclf_report_rule'))})"
                  if g(k, 'wot_nclf_auroc') is not None else 'pending (nested classifier running)')])
L.append(md_table(['Condition', 'Non-nested AUROC (withdrawn)', 'Fully nested AUROC / AUPRC'], rows))
L.append('')

L.append('## 8. Binarization threshold and depth (full-data designs)\n')
rows = []
for k in KEYS:
    if g(k, 'thr_tau1_J_gw') is None and g(k, 'thr_tau1_J_C') is None:
        continue
    def _arm(a):
        return (f"{f(g(k, f'thr_{a}_J_gw'))} / {f(g(k, f'thr_{a}_J_C'))}" + ('' if g(k, f'thr_{a}_pass') else ' (G1 fails)'))
    rows.append([name(k), f"{f(g(k, 'thr_band_gw_min'))}–{f(g(k, 'thr_band_gw_max'))} / {f(g(k, 'thr_band_C_min'))}–{f(g(k, 'thr_band_C_max'))}",
                 _arm('tau1'), _arm('tau3'),
                 _arm('ds50'), _arm('ds25'),
                 '/'.join('in' if g(k, f'thr_{a}_gw_within') else 'out' for a in ('tau1', 'tau3', 'ds25'))])
L.append(md_table(['Boundary', 'Seed band, J gateway / contact', 'τ = 1: J gateway / contact', 'τ = 3', '50% depth', '25% depth',
                   'Gateway J within band τ1/τ3/ds25'], rows))
L.append('\nJ = Jaccard with the frozen (published) set; arms are seed-1 retrains (`threshold_depth/gate1_metrics.csv`). WOT: Gate 1 '
         'passes on the frozen latent but its pass is seed-sensitive in the retrains, so gateway J is 0 '
         'where Gate 1 fails; read the contact-set J.\n')

L.append('## 9. Enrichment of the v2 lists (Table S6)\n')
_es_src = set(STEPLEVEL['enrichment']['source']) if 'enrichment' in STEPLEVEL else set()
_gap = not any(x.startswith('nulls/') for x in _es_src)
_pow = any('power_fulldepth' in x for x in _es_src)
L.append('Terms at BH q < 0.05 summed over the four pinned libraries (— = list < 5 genes). Not mapped here: '
         + ('the WOT full-depth power table (same-data, exploratory; still in the enrichment output), ' if _pow else '')
         + 'the non-strict kidney tables (exploratory), the v1 diagnostics, the label-sensitivity reference tables and the WOT serum '
         'Neural|IPS table (not one of the 27 boundaries).'
         + (' The enrichment scan skips everything under `nulls/`, so the pancreas count-split test-fold '
            'tables are not in Table S6.' if _gap else ' Pancreas count-split test-fold tables come from `nulls/`.')
         + '\n')
rows = []
for k in KEYS:
    cells = []
    for role in ('discovery', 'confirmation', 'split'):
        if g(k, f'enr_{role}_source') is None:
            cells.append('—')
        else:
            cells.append(f"{f(g(k, f'enr_{role}_bell_nsig'))} / {f(g(k, f'enr_{role}_valley_nsig'))}")
    if all(c == '—' for c in cells):
        continue
    top = next((g(k, f'enr_{r_}_bell_top') for r_ in ('split', 'confirmation', 'discovery') if g(k, f'enr_{r_}_bell_top')), '—')
    rows.append([name(k)] + cells + [top])
L.append(md_table(['Boundary', 'Discovery (frozen) bell / valley', 'Confirmation unit bell / valley', 'Count-split test fold bell / valley',
                   'Top bell term (held-out first)'], rows))
L.append('')

L.append('## 10. Analysis-level results (not per boundary)\n')
if 'simulations' in STEPLEVEL:
    sn = STEPLEVEL['simulations']
    L.append('**Simulations, null scenarios** (`simulations/summary_nulls.csv`; false boundary programs per arm):\n')
    L.append(md_table(['Scenario', 'Variant', 'Arm', 'Replicates', 'Gate 1 passes', 'False programs', 'Rate [95% CI]'],
                      [[r.config, r.variant, r.arm, f(r.n_reps), f(r.gate1_pass), f(r.false_programs),
                        ci(r.false_program_rate, round(r.fp_lo, 6), round(r.fp_hi, 6), 3)] for r in sn.itertuples()]))
    L.append('')
if 'pbmc_graphs' in STEPLEVEL:
    vb = STEPLEVEL['pbmc_graphs']
    L.append('**PBMC graph comparison, superseded** (`pbmc_graphs_allcell_hvg/verdict.json`, primary comparisons):\n')
    L.append(md_table(['Comparison', 'Metric', 'Verdict'], [[p.get('comparison'), p.get('metric'), p.get('verdict')]
                                                         for p in vb.get('primary', [])]))
    L.append('')
if 'infoflow' in STEPLEVEL:
    it = STEPLEVEL['infoflow']
    vc = it['verdict'].value_counts()
    L.append(f"**Information flow (Table S5, `labels/infoflow_table.csv`):** {len(it)} rows over {it['step'].nunique()} "
             f"analyses; " + ', '.join(f'{v} {c}' for v, c in vc.items()) + '.')
    viol = it[it['verdict'].astype(str).str.startswith('[V] VIOLATION')]
    for r in viol.itertuples():
        L.append(f'- {r.step} ({r.analysis}): {r.verdict}')
    if 'note' in it.columns:
        for r in it[it['note'].fillna('').astype(str).str.startswith('original verdict')].itertuples():
            L.append(f'- {r.step} ({r.analysis}): {r.verdict} [{str(r.note).split(" (")[0]}]')
    L.append('')
if 'enrichment' in STEPLEVEL:
    e7 = STEPLEVEL['enrichment']
    L.append(f"**Enrichment (Table S6, `enrichment/enrichment_summary.csv`):** {e7['source'].nunique()} sources, "
             f"{len(e7)} rows; {int(e7.n_sig_q05.fillna(0).sum())} terms at q < 0.05 over all sources, including the exploratory "
             "and diagnostic ones that §9 leaves out.")
    L.append('')

# pending
L.append('## 11. Pending columns\n')
if PENDING:
    for b_, c_, why in PENDING:
        L.append(f'- **{b_}**: {c_}. {why}.')
else:
    L.append('- none')
with open(os.path.join(OUT, 'master_table.md'), 'w') as fh:
    fh.write('\n'.join(L) + '\n')

# ---------------------------- discrepancies.md ------------------------------------------------
D = ['# Discrepancies\n', f'Generated {now} by `build_table.py`. Rule: where a RESULT.md and its CSV disagree the CSV '
     'is used. Part A is computed on every run (`discrepancies_auto.csv`); entries disappear once the sources agree. '
     'Part B is curated (`discrepancies_curated.md` next to the script, if present). Nothing outside `evidence_table/` was edited.\n',
     '## A. Automatic cross-checks\n']
if len(auto):
    rows = [[r['kind'], esc(str(r['item'])), esc(str(r['value_A'])), f"`{r['source_A']}`", esc(str(r['value_B'])),
             f"`{r['source_B']}`", esc(str(r['used_in_table'])), esc(str(r['note']))] for _, r in auto.iterrows()]
    D.append(md_table(['Kind', 'Item', 'Value A', 'Source A', 'Value B', 'Source B', 'Used in table', 'Note'], rows))
else:
    D.append('No automatic discrepancy.')
D.append('\nChecks that passed (no entry above): n_contact, n_A/n_B (boundaries27 vs localization); gateway counts '
         '(boundaries27 vs depth table, doublet fit, scVI-vs-BMI-scVI table); contact ratio and interface call (scVI-vs-BMI-scVI '
         'table vs localization); glmGamPoi T in '
         'the boundary-p notes vs pancreas gene calls, gastrulation replication and WOT JSONs; kidney discovery '
         'gateway counts; E15.5 frozen K (summary vs replication); scorecard localization text and count-split counts; day-null frozen '
         'MET-only log-OR vs same-day.\n')
cur = os.path.join(CODE, 'discrepancies_curated.md')
if os.path.exists(cur):
    with open(cur) as fh:
        D.append(fh.read())
with open(os.path.join(OUT, 'discrepancies.md'), 'w') as fh:
    fh.write('\n'.join(D) + '\n')

# ---------------------------- config.yaml + manifest.json -------------------------------------
# manifest.json: SHA-256, role and modification time of every input read (USED) and of this script
def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b_ in iter(lambda: fh.read(1 << 20), b''):
            h.update(b_)
    return h.hexdigest()


man = {'generated': now, 'inputs': {}, 'code': {}}
for rel in sorted(USED):
    man['inputs'][rel] = dict(sha256=sha(P(rel)), role=USED[rel], mtime=mtime(rel))
man['code']['build_table.py'] = sha(os.path.join(CODE, 'build_table.py'))
with open(os.path.join(OUT, 'manifest.json'), 'w') as fh:
    json.dump(man, fh, indent=1)
cfg = ['# Evidence table: configuration (written by build_table.py)',
       f'generated: "{now}"',
       f'python: {PATHS.PYTHON}',
       f'pandas: "{pd.__version__}"', f'numpy: "{np.__version__}"',
       'analysis: aggregation only (no test, refit or analysis); family BH computed from stored p-values',
       'family: {m: 23, alpha: 0.05, source: "Gate-1-passing boundaries (Methods)", untestable_members: "p = 1 (primary); excluded (sensitivity)"}',
       f'sensitivity_m: {M_SENS}',
       'named_program_rule: "family BH q <= 0.05 AND >= 1 glmGamPoi gene call"',
       'information_flow: {reads: "stored step outputs only; no count matrix is read", selection_steps: none}',
       'inputs:']
cfg += [f'  - {rel}' for rel in sorted(USED)]
with open(os.path.join(OUT, 'config.yaml'), 'w') as fh:
    fh.write('\n'.join(cfg) + '\n')

print('ok:', len(KEYS), 'rows,', len(T.cols), 'columns;', len(AUTO_DISC), 'auto discrepancies;',
      'named:', [name(k) for k in named], '; sig23:', [name(k) for k in sig23])
