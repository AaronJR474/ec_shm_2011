# Validation and reproduction

The [report](../docs/EC_SHM_2011_report.pdf) gives the physical assumptions and the limitations of each comparison. [The notebook](../examples/examples.ipynb) runs new example sites. The scripts below verify the release archive or recompute the study cases.

The [electronic supplement](../docs/ec_shm_2011_scientific_validation.pdf) compares the site reference, aggregation, declustering and source hypotheses. The four default calculations retain the version 0.5.0 numerical inputs.

The [supporting tables](results/supplement/) include the [comparison of 36 configurations](results/supplement/comparison.csv), [direct spectral solutions](results/supplement/direct_spectra.csv) and [site reference tests](results/supplement/site_comparisons_02s_2475yr.csv). The run identifiers record family, catalogue, observed-rate screen, Woo truncation and site input, in that order. A 1 enables the corresponding change. The retained cases are B-full-0-0-study and B_E-full-1-0-study. K760 changes the Kanno site term alone. The historical tables call the mean-rate result uhs_g. The 0.6.0 calculation verified the selected hybrids and their area branches. Version 0.6.1 checks the defaults against those archives and the new option against the independent intercept-shift test.

## Recurrence and site sensitivity

[Supplement §§5.1–5.6](../docs/ec_shm_2011_scientific_validation.pdf) use the [recurrence archive](recurrence/README.md). It includes the magnitude-class counts, the four unresolved zone assignments, the SZ2 readings for Table 21, the post-2009 ComCat extract and the two-by-two test of recurrence and the Kanno site term. The historical tables and solution archives retain their original version and column names.

The release uses `published` rates in all four XML files. Select `zone_rates="class_edge"` to repeat the lower-edge test. New site CSVs and HDF5 files record `recurrence` and `modified`. In the earlier hazard files the missing recurrence setting is interpreted as `published`. Regional runs record the setting in `settings.json` and require a new output folder for a new version or convention.

## Run the checks

Install the package following the [repository instructions](../README.md), then run these commands in the repository root. Scripts that regenerate the primary comparisons write to `validation/results/` or `figures/`. The two reference NPZ archives remain unchanged.

```bash
python -m pytest -q
python validation/recurrence/src/verify.py
python validation/audit.py
python validation/validate.py
python validation/source_curves.py
python validation/branch_rates.py
python validation/deaggregate_sites.py
python validation/figures.py
python -m validation.port_of_spain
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
| [figures.py](figures.py) | Rebuilds the maps, logarithmic spectra, residual bars and land grid figure from local data | [Figures](../figures/) |

The [example check](verify_examples.py) reads all eight HDF5 files from the unmodified notebook. It compares both spectra, every mean curve and each deaggregation bin to the full archive using the coordinates and the period values. Use the original site and period selections for this check.

## Reference values and interpretation

- The area-only benchmark contains [211 readings](evidence/spectra_2010.csv) from EUCENTRE (2010), Figures 5.26, 5.28 and 5.30. The hybrid benchmark contains [207 readings](evidence/spectra_hybrid.csv) from Lai et al. (March 2011, Research Report 2012/01), Figures 6.7, 6.11 and 6.15. Scores use matching site, period and return period only. The added 0.075s SA is excluded.
- RMS ln is the square root of the mean squared natural log ratio of calculated to read acceleration. `within_001g` counts absolute differences ≤ 0.01g. The six study-style comparisons and two mean-rate comparisons are reported separately. `B_rate` and `B_E_rate` denote columns of the same two models.
- In [branch_rates.csv](results/branch_rates.csv), `Q` equals the return period times the weighted annual rate at the reported acceleration. Component Q values sum to the total. The slope is d ln(rate) / d ln(SA). The [previous calculation at the selected settings](evidence/selected_branch_rates.csv) is a numerical cross-check, separate from the published readings.
- [Weight changes](results/weight_check.csv) compare 197 changes at 475yr from Figure 6.17. [Zone effects](results/zone_effects.csv) remove each zone in turn at the three UHS sites. These two fast comparisons use consistent log–log grid interpolation on both sides. All primary spectral scores use direct inversion. The [54 repeated points](evidence/repeated.csv) indicate how well nominally identical curves can be read.
- The map check treats the [241 usable readings](evidence/map_classes.csv) as intervals. The supplied PNG-derived [Trinidad contours](../data/README.md) are excluded from scoring. The [53 map landmarks](evidence/zone_landmarks.csv) are a separate approximate boundary check. The shapefile comparison measures conversion fidelity.
- The [sensitivity records](evidence/sensitivity/) predate this release. They retain experiments involving geometry, the depth fallback, catalogue screening, residual truncation, magnitude uncertainty and kernel normalisation. These are recorded outputs, not additional release models or a claim that every exploratory trial is regenerated by the scripts.

## Arrays and archives

The archived [B](results/B.npz) and [B_E](results/B_E.npz) contain 21 sites × 23 measures × 68 intensities. Call `load_curves(path).area_only()` to extract A or A_E. The results are in float64. A missing velocity means the study reference. The public HDF5 writer stores the same hazard quantities, model settings and input digest. The code checks the model data when it reopens a file. Calculate files from before version 0.6 again.

**Table 2. Hazard HDF5 fields.** Sites follow input order. The coordinates are longitude and latitude in degrees. Units are g, s, years, km and m/s as applicable.

| Field | Order or definition |
|---|---|
| `coords`, `vs30`, `zone_ids`, `periods_s`, `return_periods_yr`, `iml_g`, `weights` | Coordinates, site conditions, active area sources and grid definitions |
| `zone_rates`, `zone_rate_variance` | zone, site, period, intensity |
| `woo_by_depth` | Kanno / Zhao, shallow / deep, site, period, intensity. Absent for area-only models |
| `mean_rate`, `total_rate_variance`, `propagated_rate_variance` | site, period, intensity. Rates per year and variances per year squared |
| `branch_uhs` | branch, site, return period, period. The order is area, Woo–Kanno, Woo–Zhao for hybrids |
| `weighted_sa`, `rate_uhs` | site, return period, period. Weighted branch SA and inverted mean rate respectively |

The deaggregation writer creates one `case_0000000` group per input calculation. Each contains `rates` in magnitude × distance × epsilon order, the three edge arrays, active zone IDs, site metadata, acceleration, basis, total rate and a `contributions` group with the integrated rates by branch, source, GMM and component. Use `load_deaggregations(path)` to iterate in case order. The raw cube sums to the actual annual rate at that level. The paired source CSV and cube NPZ names ending in `_rate` use the common 1/R level. The other controls use the weighted SA. The companion `_summary.csv` and `_sources.csv` files give the statistics and source breakdown.


### Reading the new fields

- The [electronic supplement](../docs/ec_shm_2011_scientific_validation.pdf) explains why the published-style comparison uses weighted SA. For continuity, the reference extracts `B_g` and `B_E_g` in [comparisons.csv](results/comparisons.csv) are weighted accelerations. The suffix `_rate_g` identifies the mean-rate UHS. Historical `_uhs_error_g` fields in [weight_check.csv](results/weight_check.csv) describe the weighted comparison. New user exports use unambiguous field names.
- `effective_return_period_yr` is the reciprocal of the mean annual rate at `weighted_sa`. It has the same axes as the spectra. Direct inversion evaluates the integral again at this level. Interpolation uses the stored curves. The rate at a fixed threshold in `deaggregate` always comes from the integral.
- `total_rate_variance` treats the final branches as mutually exclusive alternatives. It combines the within-area variance times the area weight and the weighted variance between branch means. `propagated_rate_variance` retains the variance of an independent weighted sum. Both assume independent GMM and maximum-magnitude selections between zones. `q.fractiles(...)` draws independent paths for the area sum and uses the exact outer weights, including the two Woo rate masses. Only the rate quantiles are sampled. The reported reciprocal years are reciprocals of the corresponding rate quantiles. This is a reconstruction assumption.
- `moments` contains annual-rate-weighted first and second moments for magnitude, distance and epsilon. The epsilon integrals are evaluated over each normal exceedance tail, conditioning on ±3 only for area sources. For SZ1 we return the probability and residual moments to the original source centres before assigning distances.
- `summary` has one row each for the conditional mean and population standard deviation, the modal magnitude–distance cell and the modal magnitude–distance–epsilon cell. The last two rows record the bounds, midpoints and annual-rate fractions. Ties use the first maximum in array order. A midpoint in an open interval or an unused cell is NaN. Modal contributions measure probability mass, which depends on bin width.
- To reproduce the supplement map example run `python -m validation.port_of_spain`. The inputs are the three [map intervals](evidence/map_classes.csv) for site 6 at 2,475 years. The plotted MCE curve uses two mapped parameters. PGA is shown separately. The [tests](../tests/test_asce705.py) cover the knots, intermediate values, end rules, transition periods, post-TL decay and the old MATLAB example.

## Regional output

The [regional notebook](../examples/ec_psha_deagg_full.ipynb) uses the [land grid](../data/README.md#how-the-grid-was-made) at the spacing you choose. The run folder contains `sites.h5`, `settings.json` and the results. The grid links a site ID to its coordinates, island and place. Site IDs apply to that grid only. Use the original coordinates in the [site notebook](../examples/examples.ipynb) for direct comparisons with the report.

`settings.json` holds the grid, periods, return periods, acceleration levels, area rates and a digest of the model inputs. Every later call compares its settings with this file and names any difference. The bins of the deaggregation are kept in `deagg/settings.json`. Each result file carries the run identifier and its site IDs, which are checked before the file is reused. An interrupted part is calculated again.

**Table 3. Contents of a run folder.** The examples refer to B_E on Dominica.

| File | Main datasets |
|---|---|
| `UHS/UHS_B_E.h5` | `weighted_sa` (weighted ordinates) and `rate_uhs` (inverted mean rate), in g, both indexed by site, return period and oscillator period. `effective_return_period_yr` gives the true return period of the weighted ordinates on the same axes. The axes are `return_periods_yr` and `periods_s`. For A and A_E the two spectra refer to the same HDF5 array after an exact equality check. |
| `haz_curves/haz_curves_B_E.h5` | `mean_rate[site, period, level]` in yr⁻¹. The axes are `periods_s` and `iml_g`. |
| `deagg/dominica/deagg_B_E_SA0.2s_2475yr.h5` | `rates[site, magnitude, distance, epsilon]` in yr⁻¹ at the acceleration `iml_g[site]` from `rate_uhs`. The attributes `period_s` and `return_period_yr` give the target. `source_rate[site, source_label]` holds the contributions, with the branch, source, ground-motion model and component in `source_labels`. `moments` and `summary` hold the raw integrals and the statistics. |
| `batches/dominica/B_E_0000.h5` | The curves and spectra of up to 256 sites. `run_grid` reads these files when you add deaggregation. |

Every file has `site_id`, `objectid` and `coords` (WGS84 longitude, latitude). A selection of islands adds the name to the exported spectra and curves, for example `UHS_B_E_dominica.h5`. Values are float64 with lossless compression. A file receives its final name only when it is complete.

Use `nearest_site` followed by `read_site` as shown in the [README](../README.md#regional-hazard-curves-uhs-and-deaggregation). To stream every site in a deaggregation file, use `load_deaggregations`. A mean hazard curve alone cannot recover the joint distribution in magnitude, distance and residual. For separate zone curves use `calculate`.

### Read one grid point

Run from the repository root after the island has been calculated. The nearest centre must lie on the same island.

```python
from pathlib import Path
from ec_psha_2011.grid import outlines, read_grid
from ec_psha_2011.regional import nearest_site, read_site

out = Path.home() / "ec_shm_2011_results" / "published_450m"
sites, _ = read_grid(out / "sites.h5")
polygons, _, _ = outlines("data/ec_coastlines.shp")
point = nearest_site(sites, polygons, -61.32, 15.42)
views = read_site(out, point, period=0.2, return_period=2475)
print(point["place"], point["site_id"], point["offset_m"])
for model, view in views.items():
    d = view.deaggregation
    print(model, d.iml_g, 1 / d.total_rate)
```

The statistics can also be read without loading a rate cube.

```python
import h5py
import numpy as np
import pandas as pd

with h5py.File(out / "deagg/dominica/deagg_B_E_SA0.2s_2475yr.h5", "r") as f:
    row = np.flatnonzero(f["site_id"][:] == point["site_id"])[0]
    table = f["summary"]
    print(
        pd.DataFrame(
            table[row],
            index=table.attrs["statistics"].split(","),
            columns=table.attrs["columns"].split(","),
        )
    )
```

To read a spectrum directly, open the appropriate UHS file. In the regional file the row equals the site ID. The example returns all 23 ordinates for B_E at 2,475 years.

```python
import h5py

with h5py.File(out / "UHS" / "UHS_B_E.h5", "r") as f:
    row = point["site_id"]
    assert f["site_id"][row] == row
    j = list(f["return_periods_yr"][:]).index(2475)
    periods = f["periods_s"][:]
    weighted = f["weighted_sa"][row, j, :]
    mean_rate_spectrum = f["rate_uhs"][row, j, :]
```

### Storage and numerical checks

The notebook uses 20 magnitude intervals of 0.2, 30 hypocentral distance intervals of 20km and 18 residual intervals. The residual bins include both open tails beyond ±4. Each 20 × 30 × 18 float64 cube occupies 86,400 bytes before compression. Finer detail requires a new deaggregation, because the bins cannot be divided afterwards.

For 56,432 sites, four models, 23 measures, 68 levels and four return periods, the exported curves occupy 2.82GB and the spectra and effective periods 415MB before compression. Twelve targets for the four models on Trinidad and Tobago, Barbados, Grenada and Dominica give 1,581,600 cubes, or 137GB. The finished files take 253MB for the spectra, 2.13GB for the curves and 21.6GB for the deaggregation. The run folder also keeps the working files of the curves and spectra. Check the disk usage as the calculation progresses.

`python -m validation.regional_pilot` compares the regional calculation with separate single-site runs at the 450m centres nearest the three report locations. The [144 cases](results/regional_pilot.csv) cover four models, three periods and four return periods.

**Table 4. Largest differences in the 144 cases.**

| Quantity | Largest difference |
|---|---|
| Spectral acceleration, relative | 3.6 × 10⁻⁶ |
| Rate in one deaggregation bin, as a share of the total rate | 3.1 × 10⁻⁷ |
| Absolute value of R × total rate − 1 | 1.1 × 10⁻⁵ |

The last value reflects the shared tables. The deaggregation evaluates the sources again at the stored acceleration, so its total recovers 1/R to the accuracy of that acceleration. The program stops if the difference exceeds 10⁻⁴.

The lookup page stores each bin on a logarithmic 8-bit scale and leaves out bins below 5 × 10⁻⁶ of the total rate. The statistics and accelerations on the page keep their full precision. In our checks, the height of a column in the 3D plots differed from the calculation by less than 0.1 percentage points. Use the HDF5 files for further calculations.

The [regional tests](../tests/test_regional.py) cover reuse, changed settings, interruption, islands within places and the comparison with a single site. The [export tests](../tests/test_regional_export.py) decode the files of the page and compare them with the stored results.
