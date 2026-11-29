"""Helpers shared by the scripts in ``analysis/``.

paths        locations from ``analysis/paths.yaml`` (work, original archive, data, figures, R).
core         the gateway-analysis library as used for the reported analyses (interface test, count split,
             program test, nulls, doublets, coherence, simulation generator, representations, readers).
bmi_model    BMI-scVI model class and the sparse BMI graph used for the atlas analyses.
train        training recipe of the original BMI-scVI models (used to retrain on new inputs).
constants    default training settings of that recipe.
original_procedure
             the original (preprint) gateway procedure, used as a comparison arm.

The public package ``gateway`` (repository root) is a cleaned re-implementation of ``core`` with a
different interface; the scripts here keep the code they were run with.
"""
