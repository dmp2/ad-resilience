"""SEA-AD QNP regional mapping: the implementation behind ``src/scripts/map_qnp_region.py``.

General methods (representation, search, stacking rules, atlas tables, transformation graphs,
donor-MRI reference preparation) live in :mod:`section_mapping` and carry no dataset knowledge.
This package holds the QNP-specific steps that read jobs, slides and saved records:

``regional_cortex``       cortical adapter (``mtg``: MTG, DLPFC) into AHRAv2
``regional_hippocampus``  hippocampal adapter into AHRAv2
``regional_native``       any region into a donor-native MRI reference (``--reference donor_flair``)
``particles``             slide inventory and gray/white + OD particles
``multistain``            rigid inter-stain alignment into the reference stain's frame
``stacking_workflow``     roles, stacking coordinate, priors, candidates, stacking -> xIV hand-off
``atlas_planes``          atlas set-up, oblique-plane scan, the atlas-plane -> xIV input writer
                          and the post-fit anatomical evaluation
``hippocampus_*``         hippocampal crops, atlas cache, measures, matched localization,
                          native fits and anatomical review

Figures from saved runs live in :mod:`visualization` (``python -m visualization.cli anatomy``).
Historical stage CLIs are at tag ``qnp_anatomy_preconsolidation_20261216``.
"""
