# EC SHM 2011 | Recurrence and site sensitivity

The version 0.6.1 reports use the original 0.6.0 calculations as the published-rate controls. The default model values are unchanged. The technical report summarises the findings in §§5.3, 6.4, 11.3 and 15.1. The electronic supplement gives the analysis in §§5.1–5.6, pp. 8–14. The factorial calculations use the following three sites.

| Site number | Location | Longitude | Latitude |
|---|---|---:|---:|
| 0 | Dominica | −61.32 | 15.42 |
| 3 | Barbados | −59.57 | 13.12 |
| 6 | Port of Spain | −61.50 | 10.65 |

## Check the findings

Use the Python 3.12 environment for ec_psha_2011 v0.6.1, including OpenQuake hazardlib 3.26.2 and the dependency versions in [requirements.txt](../../requirements.txt). Run from the directory containing this README. This command uses NumPy, pandas and the saved tables.

```sh
python src/verify.py
```

The class-edge calculation in `src/factorial.py` shifts intercepts in memory. It provides an independent check on the package option, which scales the two upper-magnitude branch rates directly. Run the script with the unmodified XML files. Applying both shifts to one calculation would count the adjustment twice. The K760 case changes Kanno alone. Passing `vs30=760` at the site changes all equations that have a velocity term.

The following analyses are independent of the full regional notebook. Each script writes into the existing results directory. Figure regeneration writes to a local `figures/` folder. Rebuilding the PDFs alone does not update the numbers in their text.

| Command | Purpose |
|---|---|
| `python src/refit.py` | Compare the completeness and assignment alternatives with Table 5.5 of Lai et al. (2011) and Table 5 of Bozzoni et al. (2011). |
| `python src/sz2.py` | Recalculate the isolated and total PGA curves using the nine stored readings for SZ2 and seven for the total. |
| `python src/post.py` | Recreate the post-2009 selection, event decisions and expected counts using the archived ComCat snapshot. |
| `python src/class_d.py` | Recompute the illustrative 270m/s site case for Figure 3. |
| `python src/factorial.py` | Recalculate the class-edge spectra and check all four cases by direct integration at PGA, 0.2s and 1s. This is the slow step. |
| `python src/compare.py` | Evaluate the 211 area and 207 hybrid readings. Each logarithm uses acceleration in g in numerator and denominator. |
| `python src/plots.py` | Redraw supplement Figures 5, 6 and 7. |
| `python src/verify.py` | Check totals, control spectra, branch invariance and numerical closure. |

The `src` directory contains the validation scripts. For the original comparisons see the [validation guide](../README.md). The two controls in `data/direct_control.csv` are the study and Kanno-only 760m/s runs from the v0.6.0 archived direct solutions. The study cases also have an independent file comparison against the matched rows from `validation/results/comparisons.csv`, saved as `data/release_control.csv`.

## Interpret the results

- `results/regressions.csv` and `counts.csv` preserve the initial fits and integer count tests. The latter distinguish lower edges and midpoints. The test assignments in `assignment_example.csv` are a non-unique historical reconstruction. No corrections are written to the distributed event catalogue. In `fit_checks.csv`, match requires both parameters and both standard errors to agree at three decimals. Magnitude slopes are stored as positive values.
- `results/sz2_points.csv` includes the central readings and a common shift of one pixel in each direction. Coordinates are relative to the embedded 500 by 560 pixel image in Bozzoni et al. (2011), Figure 19a. `dominica.csv` contains the two sets of calculations. The earlier area comparison with 2010 spectra comes from `data/area_tests.csv`.
- `results/event_check.csv` retains the entire search area. For counts, require zone greater than zero and time within [2009-07-01, 2026-12-22) UTC, then apply the chosen retention flag and its magnitude threshold. A retained event outside the zone mask or time interval does not count. The columns ending in parent record the first qualifying larger event or earlier event in a tie. `difference_55.csv` gives the seven records whose inclusion differs at 5.5.
- `results/post_counts.csv` reports cumulative thresholds. The margins window is the principal calculation. The preferred_MD16.26 selection uses the original preferred type with conversion and corresponds to pref_proxy. The `Lai` selection uses the multiple-estimate hierarchy of Lai et al. (2011, §§3.1.4–3.1.5), MD intercept 16.14 and mw_proxy. Lai_MD16.26 tests the other intercept. The unconverted preferred row mixes scales. The archive also gives results without guard areas, with rounding and with alternative declustering. Window GK uses an alternative piecewise duration for comparison. The Poisson intervals are two-sided Garwood limits on the expected count with exposure fixed.
- `results/factorial.csv` gives the 2,208 direct hybrid calculations and their constituent area ordinates. Family B supplies A and B_E supplies A_E. K_g and Z_g are the two unweighted Woo branch accelerations. Only uhs_g is the hybrid UHS. The class-edge adjustment changes the area-source intercepts alone. K760 modifies Kanno across area and Woo without changing other equations. No installed file is edited. In `results/effects.csv`, the additive interaction is both − edge − K760 + historical. The logarithmic interaction is ln(both × historical / (edge × K760)).
- `results/scores.csv` includes site and pooled errors. `closure.csv` reports the relative error of each of the three branch targets and the weighted rate at its own UHS. The last column checks the annual rate implied by the weighted spectral acceleration against its effective return period.

## Sources and limitations

Lai et al. (2011) and EUCENTRE (2010) are in the [references folder](../../references/). The vector readings in `data/fig59.csv` can optionally be regenerated with PyMuPDF and `python src/digitise.py path/to/Lai_report.pdf`. The technical report and supplement contain the full references. The USGS [ANSS Comprehensive Earthquake Catalog](https://earthquake.usgs.gov/data/comcat/) snapshot was queried on 22 December 2026 through the [FDSN event service](https://earthquake.usgs.gov/fdsnws/event/1/). The two query files, preferred CSV and compact QuakeML magnitude extract are in data. Use `python src/extract.py path/to/response.xml` to recreate the magnitude list from the response to the all-magnitudes query. The live catalogue can change. Use the archived tables for repeatability.

Counts depend on catalogue completeness, magnitude conversion and selection. The implied rates at each threshold are computed for the bounded area recurrence. They are neither Woo rates nor acceleration exceedance rates. The fitted intercepts and the original event assignments cannot be uniquely recovered from these checks. These materials are for research and are unsuitable for design or risk decisions. The text, figures and analysis code follow the repository licence, GPL v3.0. External data and publications retain their own terms.
