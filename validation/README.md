# Validation and reproduction

The [report](../docs/EC_NSHM_2011_pre_release_report.pdf) gives the physical assumptions and the limitations of each comparison. [The notebook](../examples/examples.ipynb) runs new example sites. The scripts below verify the release archive or recompute the study cases.

## Run the checks

Install the package following the [repository instructions](../README.md), then run these commands in the repository root. Each script writes to `validation/results/` or `figures/`. The two reference NPZ archives remain unchanged.

```bash
python -m pytest -q
python validation/audit.py
python validation/validate.py
python validation/source_curves.py
python validation/branch_rates.py
python validation/deaggregate_sites.py
python validation/figures.py
python validation/verify_examples.py
```

For a complete recalculation use `python validation/validate.py --recompute --workers 2`. It compares fresh zone and branch curves, variance arrays and both sets of spectral ordinates with the archived calculations. The two hybrids contain both complete area calculations. One worker is sufficient. If you installed a wheel previously, use a separate environment for an editable checkout. A Numba cache left in the old installation directory can mask an editable import after the wheel is removed. Runtime and memory increase with site count, unique velocities and the empirical depth distribution in SZ1. Use separate output prefixes for your own runs.

**Table 1. What the scripts check.** Site IDs are the zero-based rows of [known_points.csv](known_points.csv). IDs 0, 3 and 6 are Dominica, Barbados and Port of Spain. The example notebook instead numbers those sites 0, 1 and 2.

| Script | Comparison | Output |
|---|---|---|
| [audit.py](audit.py) | All 15 polygons against the original shapefile, whole-zone rates, 150 paths, 1,204 events, 65 SZ1 depths, rock Kanno and Zhao medians | [Zones](results/zones.csv), [paths](results/branches.csv), [rock checks](results/event_checks.csv), [withheld depths](results/depth_check.csv) |
| [validate.py](validate.py) | 21 sites, 23 measures, four return periods, monotonic annual rates and eight spectral comparisons | [Direct spectra and readings](results/comparisons.csv), [scores](results/scores.csv), [maps](results/map_check.csv) |
| [source_curves.py](source_curves.py) | Direct PGA rates at the points read from Bozzoni et al. (2011), Figure 19. Includes a regional fallback without the event screen | [Dominica source curves](results/dominica_pga.csv) |
| [branch_rates.py](branch_rates.py) | Rates, weighted contributions, local log slopes and the ratio to 1/R at 207 reference levels for B and B_E. SciPy evaluation checks all branch and mean-rate roots independently of the compiled solver | [414 cases](results/branch_rates.csv) |
| [deaggregate_sites.py](deaggregate_sites.py) | Four models × three sites. Checks rate closure at a stored grid point, at the rate-consistent level and against source marginals | [Summary](results/deaggregation.csv), [24 pairs of cubes and contributions](results/deaggregation/) |
| [figures.py](figures.py) | Rebuilds the gallery from local data, including the maps and stacked residual bars | [Figures](../figures/) |

The [example check](verify_examples.py) reads all eight HDF5 files from the unmodified notebook. It compares both spectra, every mean curve and each deaggregation bin to the full archive using the coordinates and the period values. Use the original site and period selections for this check.

## Reference values and interpretation

- The area-only benchmark contains [211 readings](evidence/spectra_2010.csv) from EUCENTRE (2010), Figures 5.26, 5.28 and 5.30. The hybrid benchmark contains [207 readings](evidence/spectra_hybrid.csv) from Lai et al. (March 2011, Research Report 2012/01), Figures 6.7, 6.11 and 6.15. Scores use matching site, period and return period only. The added 0.075 s SA is excluded.
- RMS ln is the square root of the mean squared natural log ratio of calculated to read acceleration. `within_001g` counts absolute differences ≤ 0.01 g. The six study-style comparisons and two mean-rate comparisons are reported separately. `B_rate` and `B_E_rate` denote columns of the same two models.
- In [branch_rates.csv](results/branch_rates.csv), `Q` equals the return period times the weighted annual rate at the reported acceleration. Component Q values sum to the total. The slope is d ln(rate) / d ln(SA). The [previous calculation at the selected settings](evidence/selected_branch_rates.csv) is a numerical cross-check, separate from the published readings.
- [Weight changes](results/weight_check.csv) compare 197 changes at 475 yr from Figure 6.17. [Zone effects](results/zone_effects.csv) remove each zone in turn at the three UHS sites. These two fast comparisons use consistent log–log grid interpolation on both sides. All primary spectral scores use direct inversion. The [54 repeated points](evidence/repeated.csv) indicate how well nominally identical curves can be read.
- The map check treats the [241 usable readings](evidence/map_classes.csv) as intervals. The supplied PNG-derived [Trinidad contours](../data/README.md) are excluded from scoring. The [53 map landmarks](evidence/zone_landmarks.csv) are a separate approximate boundary check. The shapefile comparison measures conversion fidelity.
- The [sensitivity records](evidence/sensitivity/) predate this release. They retain experiments involving geometry, the depth fallback, catalogue screening, residual truncation, magnitude uncertainty and kernel normalisation. These are recorded outputs, not additional release models or a claim that every exploratory trial is regenerated by the scripts.

## Arrays and archives

The archived [B](results/B.npz) and [B_E](results/B_E.npz) contain 21 sites × 23 measures × 68 intensities. Call `load_curves(path).area_only()` to extract A or A_E. The results are in float64. A missing velocity means study rock. The public HDF5 writer stores the same hazard quantities, model settings and input digest. The code verifies compatibility when reopening a file. Recompute older 0.4 archives before using these readers.

**Table 2. Hazard HDF5 fields.** Sites follow input order. The coordinates are longitude and latitude in degrees. Units are g, s, years, km and m/s as applicable.

| Field | Order or definition |
|---|---|
| `coords`, `vs30`, `zone_ids`, `periods_s`, `return_periods_yr`, `iml_g`, `weights` | Coordinates, site conditions, active area sources and grid definitions |
| `zone_rates`, `zone_rate_variance` | zone, site, period, intensity |
| `woo_by_depth` | Kanno / Zhao, shallow / deep, site, period, intensity. Absent for area-only models |
| `mean_rate`, `combined_rate_variance` | site, period, intensity. Rates per year and variances per year squared |
| `branch_uhs` | branch, site, return period, period. The order is area, Woo–Kanno, Woo–Zhao for hybrids |
| `uhs`, `rate_uhs` | site, return period, period. Weighted branch SA and inverted mean rate respectively |

The deaggregation writer creates one `case_0000000` group per input calculation. Each contains `rates` in magnitude × distance × epsilon order, the three edge arrays, active zone IDs, site metadata, acceleration, basis, total rate and a `contributions` group with the integrated rates by branch, source, GMM and component. Use `load_deaggregations(path)` to iterate in case order. The raw cube sums to the actual annual rate at that level. The CSV and NPZ controls ending in `_rate` use the common 1/R level. The other controls use the weighted UHS ordinate.
