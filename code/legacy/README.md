# Legacy scripts

These scripts are earlier iterations of the dual-brain analysis kept for provenance. They are **not** part of the final figure pipeline and may produce diagnostic figures with earlier event counts, different ΔA signs, or different parameter settings.

- `step01_hyperbrain_auto_v2.py`
- `step01_hyperbrain_minimal.py`
- `step02_hyperbrain_cross_only.py`
- `step03_hyperbrain_emergence.py`
- `step04_hyperbrain_final.py`
- `step05.py`
- `step06.py`
- `step08.py`
- `inter_2_snippet.py` (a code fragment, not a standalone script)

Their `data_dir` defaults to `$PRDBE_DATA_DIR/dual_brain_ds004103` or `data/dual_brain_ds004103`. They are retained only so that the development trail is auditable; use the scripts in `code/` for the manuscript figures.
