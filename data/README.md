# Data folder

Raw data are not included in this package. Place them here (or point `PRDBE_DATA_DIR` at an external folder) using the layout below.

```
data/
├── eeg_binocular/          # Binocular rivalry EEG
│   ├── all_trials_hysteresis_results.npz
│   └── **/*riv_12.mat
├── ecog_prios/             # PRIOS ECoG anesthesia
│   ├── clin_raw.fif
│   ├── prop_raw.fif
│   ├── *_events.tsv
│   ├── evoked_clin.fif     # created by code/fig4_ECoG_evoked_response.py
│   └── evoked_prop.fif     # created by code/fig4_ECoG_evoked_response.py
├── fmri_michigan/          # Michigan fMRI anesthesia
│   └── fmri_topology_fast_results.npz
├── dual_brain_ds004103/    # OpenNeuro ds004103, subject S11 A/B
│   ├── sub-s11A_..._bold.nii
│   ├── sub-s11B_..._bold.nii
│   └── sub-s11A_..._events.tsv
└── derived/                # small derived arrays, included in this package
```

## Included derived arrays

- `derived/v7_da_vs_fc.npz` — ΔA and FC curves for Fig8 (`corr_da_fc = -0.557`).
- `derived/v7_hysteresis_results.npz` — `all_fc`, `all_deltaA`, binned branches and stored area for the earlier parameter set (`figures/sensitivity_hysteresis_early_params.png`).
- `derived/v7_hysteresis_bootstrap.npz` — bootstrap result for the earlier parameter set (bootstrap p = 0.968, not the surrogate p = 0.415 shown in `figures/sensitivity_hysteresis_early_params.png`).

`derived/legacy/` contains older lobe-level and exploratory arrays. They are not required for the manuscript figures.

## Raw data sources

- Binocular rivalry EEG: see the manuscript for the Engel et al. source and access conditions.
- PRIOS ECoG: see the manuscript for the PRIOS source and access conditions.
- Michigan fMRI: see the manuscript for the Michigan anesthesia study source.
- Dual-brain fMRI: OpenNeuro ds004103 — https://openneuro.org/datasets/ds004103

Raw data are not redistributed here because of size, licensing, and data-use terms. Please obtain them from the original sources.
