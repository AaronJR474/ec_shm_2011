# Changes in 0.6.1

24 December 2026

- The four default hazard calculations are unchanged. Published zone coefficients remain the reference for reproducing the 2010 and 2011 comparisons.
- `calculate`, `run_grid` and the command line accept the class-edge sensitivity. The choice follows the result into deaggregation and the output files. Changes to the source parameter table also mark a run as modified.
- The [technical report](docs/EC_SHM_2011_report.pdf) and [supplement](docs/ec_shm_2011_scientific_validation.pdf) document the class centres, the SZ2 curve, post-2009 counts and the effect of changing Kanno’s site term. The [validation files](validation/recurrence/README.md) include the data, scripts and numerical comparisons.
- The technical report opens with an executive summary. Both documents distinguish the 2011 report, Lai et al. (2011), from the 2011 paper, Bozzoni et al. (2011).

## Regional calculation

- `run_grid` covers the whole workflow: hazard curves, UHS and deaggregation. It keeps one run folder, reuses everything already in it and calculates only what is missing. If the grid or spectra differ, it stops and names the setting. `deaggregate_grid` runs the last stage under its own name.
- Choose islands by name with `places` and `deagg_places`. A place includes all of its islands.
- Curves and spectra use sums shared by every site. Deaggregation evaluates all models and targets in one pass over the sources. See the [comparison](tests/test_regional_tables.py) and the [pilot checks](validation/results/regional_pilot.csv).
- `run_grid` no longer takes `solver`, `packed`, `full_curves`, `batches` or `batch_size`. Regional folders from earlier versions cannot be continued. Start a new folder.
- `export_region` writes the spectra and curves of the region or of chosen islands. Deaggregation is stored in one file for each island, model and target.
- `export_web` writes a static lookup page with a hazard map, spectra, deaggregation, source zones with their parameters and the earthquake catalogue. A [workflow](.github/workflows/pages.yml) publishes it on GitHub Pages.
- Every public function describes its inputs and results and has an example.
- Files saved by version 0.5 can no longer be read. Calculate them again. The `combined_rate_variance` property has been removed. Use `propagated_rate_variance`.

## Coastline

- The grid uses the [OpenStreetMap coastline](data/README.md#how-the-grid-was-made). The earlier outlines were displaced by about 100–700m on the islands we checked. Island and place names are part of the shapefile.
- The 450m grid has 56,432 sites and the [150m grid](data/ec_shm_2011_grid_150m.h5) has 507,889 points. Site IDs and `objectid` values differ from earlier grids.

## Figures

- `summary_plot` puts the deaggregation of one to four models in one figure. `finish` saves or shows any figure.
- The figures state the true return period of each acceleration. `curves` shows it under both spectra. Distance axes extend at least to 300km and to the furthest column drawn.

# Changes in 0.6.0

The four calculations retain the source parameters, catalogue inputs, ground-motion equations and weights of 0.5.0. The release separates the historical spectral comparison from the UHS on the mean annual rate curve.

## Moving from 0.5.0

- Specify the model by name when repeating calculations. The new default in Python and the command line is `B_E`. The default site condition still follows the study.
- Change hybrid `q.uhs` to `q.weighted_sa` for the former output. The ambiguous hybrid alias raises an error. `q.rate_uhs` is the UHS on the mean-rate curve for every model. A and A_E retain `q.uhs` as an alias of the same area UHS.
- For a historical-ordinate deaggregation, replace `basis="uhs"` with `basis="weighted_sa"`. The default at a specified return period remains `basis="rate"`. A fixed acceleration uses `iml_g`.
- New user CSVs have `weighted_sa_g`, `rate_uhs_g` and `effective_return_period_yr`. The model and modified flag accompany the branch and site fields. HDF5 and NPZ hazard files store the names without the acceleration suffix, package and OpenQuake versions, and the two rate variances.
- Site readers support 0.5 hazard and deaggregation archives. A legacy hybrid file may require a fresh rate evaluation to recover the effective years. Legacy cubes have modal cells but lack the unbinned moments. Start a separate output directory for the new regional layout.
- `total_rate_variance` is the logic-tree variance. `propagated_rate_variance` preserves the earlier independent weighted-sum statistic. The former `combined_rate_variance` property is deprecated. Use `fractiles` at a common acceleration to examine rate quantiles.

## Documentation and verification

- Added the [electronic supplement](docs/ec_shm_2011_scientific_validation.pdf), [ASCE 7-05 example](tools/asce705_de.py) and documentation of the reconstructed area-source catalogue.
- Added deaggregation means, standard deviations, modal cells, tectonic and source contributions, and corresponding notebook examples. Both HDF5 workflows retain the full annual rate cubes.
- Recomputed the reference curves at 21 sites. The regional pilot used three actual grid centres with all 23 intensity measures and all twelve deaggregation targets. See the [validation notes](validation/README.md).

## Previous release, 0.5.0

The repository is now named `ec_shm_2011`. The Python import remains `ec_psha_2011`.

- The [technical report](docs/EC_SHM_2011_report.pdf) documents the source models, assumptions, comparisons and limitations. Spectral plots now use a logarithmic acceleration axis.
- The [regional notebook](examples/ec_psha_deagg_full.ipynb) runs the full regular grid at 450m by default. Section 4.1 exports separate regional HDF5 files for the curves, UHS and deaggregation of each model. It reports site progress, saves both spectra and twelve deaggregations per model and site in restartable batches, and compares the four models at the nearest centre on the same land outline.
- A and B retain the original source and GMM choices. A_E retains the printed Kanno coefficients, SZ1 line ruptures and empirical depths.
- B_E uses the full A_E area term, retains the regional inverse-distance depth fallback and screens pre-completeness event rates. The older unscreened sensitivity is recorded in [depth_screen.csv](validation/evidence/sensitivity/depth_screen.csv). To recover the physical settings of that sensitivity, copy [model_B_E.xml](ec_psha_2011/models/model_B_E.xml), change `screen_events` to `"false"` and pass the path to `calculate`.
- The default solver now evaluates the hazard integral at trial accelerations. `solver="interpolate"` reproduces the grid-based inversion. `STUDY_PERIODS` selects the 22 study measures. The new default also includes SA(0.075s).
- `uhs` weights branch ordinates. `rate_uhs` inverts the mean annual rate. The deaggregation default with a return period is now `basis="rate"`. Specify `basis="uhs"` to deaggregate at the historical comparison level.
- XML files define the four models and the ground-motion sets. Use `from ec_psha_2011 import calculate` and the returned object's `spectra()`, `to_hdf5()` or `save()` methods.
- Explicit Vs30 values activate model-specific site terms. The notebook illustrates site and zone comparisons with fixed-acceleration deaggregation.
- The HDF5 and NPZ hazard readers verify model inputs. Archives saved under earlier schemas require recalculation.
