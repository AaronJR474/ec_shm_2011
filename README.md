# Eastern Caribbean seismic hazard model (2011)

**Research pre-release 0.5.0rc1** · [Examples notebook](examples/examples.ipynb) · [Model and validation report](docs/EC_NSHM_2011_pre_release_report.pdf) · [Reference data](data/README.md) · [Reproduce the checks](validation/README.md)

This package reconstructs the horizontal rock hazard in the 2010 and 2011 EUCENTRE reports and [Bozzoni et al. (2011)](https://doi.org/10.1785/0120100208). Calculate annual exceedance curves, uniform hazard spectra (UHS) and deaggregation at one or more sites. The original EZ-FRISK inputs and modified KERFRACT code were unavailable. The [report](docs/EC_NSHM_2011_pre_release_report.pdf) identifies the assumptions we made and where the results still differ. The calculations are for research and replication.

![Area-only spectra at Dominica, Barbados and Port of Spain](figures/01_model_A.png)

**Figure 1. Model A and the 2010 area-only spectra.** Circles give the readings from EUCENTRE Figures 5.26, 5.28 and 5.30. The two curves correspond to 475 and 2,475 years. The period axis uses square-root spacing.

## Choose a model

**Table 1. Model definitions and XML inputs.** Select any model by ID or point `calculate` to a copy of its XML file.

| Model | Area sources | Catalogue-based seismicity |
|---|---|---|
| [A](ec_psha_2011/models/model_A.xml) | 15 zones, higher-precision Kanno coefficients, SZ1 point source at 19.1 km | None |
| [A_E](ec_psha_2011/models/model_A_E.xml) | Printed Kanno coefficients, finite SZ1 line ruptures and 65 observed depths | None |
| [B](ec_psha_2011/models/model_B.xml) | A | Nearest-event depth fallback, all event years |
| [B_E](ec_psha_2011/models/model_B_E.xml) | A_E | Regional inverse-distance depth fallback, completeness screen on observed event rates |

Each area source has two upper magnitudes and five ground-motion branches. The hybrids use 65% area, 15% Woo–Kanno and 20% Woo–Zhao. Both include background seismicity. **E** denotes the experimental reconstruction. The screen in B_E leaves the bandwidth, depth donors, local maximum magnitude and background fit unchanged.

The top-level [model files](ec_psha_2011/models/) control the active zone IDs, SZ1 geometry, Kanno coefficients, final weights and Woo choices. They use the [zone parameters](ec_psha_2011/data/source_zones/zone_parameters.csv), [polygons](ec_psha_2011/data/source_zones/source_zones.geojson), [GMM weights](ec_psha_2011/data/source_zones/gmpe_sets.xml) and [catalogue](ec_psha_2011/data/catalogue/ec_catalogue_1530_2009.csv). These XML files use this package’s schema. They are not OpenQuake NRML input files. See [all 150 paths](validation/results/branches.csv) and the [Gutenberg–Richter table](validation/results/zones.csv).

## Install and run

From the extracted repository, use a fresh Python 3.12 environment. The following installation uses the OpenQuake wheel for hazardlib. The full engine declares a separate native GDAL dependency. The calculations here run without the engine services or the GDAL Python bindings. With this lightweight installation, `python -m pip check` reports the engine’s unmet GDAL requirement. For a full engine environment with compatible GDAL already installed use `python -m pip install -e ".[examples,test]"` instead.

```bash
python -m venv .venv
# Activate with source .venv/bin/activate on Linux or macOS
# In Windows PowerShell use .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --no-deps openquake.engine==3.26.2
python -m pip install --no-deps -e .
python -m pip install jupyterlab ipykernel
python -m jupyter lab examples/examples.ipynb
```

Open the notebook in the environment where you installed the package. Running it recomputes the examples and replaces the files in `examples/outputs/`. For a quick look without reintegrating, load the archived spectra.

```python
from ec_psha_2011 import calculate, deaggregate, load_curves

q = load_curves("validation/results/B_E.npz")
print(q.spectra().query("site == 6 and return_period == 2475 and period == 0.2"))
```

### Calculate a site or a set of sites

```python
sites = [(-61.32, 15.42), (-59.57, 13.12), (-61.50, 10.65)]
full = calculate(sites, model="B_E", periods=[0, 0.075, 0.2, 1, 3],
                 return_periods=[475, 2475])
print(full.spectra().head())
full.to_hdf5("results/hazard_B_E.h5")

# Optional site terms. The velocities are examples in m/s.
site_case = calculate(sites, "B_E", periods=[0, 0.2, 1], vs30=[450, 300, 360])
one = calculate((-61.50, 10.65), "A", periods=[0, 0.2, 1])
```

- Supply **longitude, latitude** in decimal degrees, west negative. Use a pair, a sequence of pairs, triples including Vs30, or a DataFrame with `lon`, `lat` and optional `vs30`. A scalar velocity applies to every site. Row order is preserved.
- **Study rock is the default** (`vs30=None` or `"rock"`). The reference condition follows each GMM. A numeric value invokes its site terms and can differ from study rock even at 760 m/s. The non-rock extension has no independent historical benchmark.
- PGA is `0`. The 5%-damped defaults are PGA and SA at 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.75, 0.9, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75 and 3 s. `STUDY_PERIODS` omits the added 0.075 s. Some GMMs require interpolation between tabulated periods.
- Return periods default to 95, 475, 975 and 2,475 years. Accelerations are in g. Curves are annual exceedance rates. The direct solver evaluates spectra on first access. Use `solver="interpolate"` for a faster grid estimate. Out-of-range levels give `NaN`. Extend `levels` if needed.

### Which spectrum should I use?

**Table 2. Outputs from a hazard calculation.** Use the same definition for all cases being compared.

| Attribute | Meaning | Array order |
|---|---|---|
| `full.mean_rate` | Weighted annual exceedance rate at each `iml_g` | site, period, level |
| `full.uhs` | Weighted branch accelerations at 1/R, used for the historical comparison | site, return period, period |
| `full.rate_uhs` | Inversion of the mean annual rate at 1/R | site, return period, period |
| `full.branch_uhs` | Individual branch accelerations | branch, site, return period, period |

For A and A_E both UHS definitions coincide. For B_E at Port of Spain, SA(0.2 s) at 2,475 years is 1.5355 g by weighted ordinates and 1.7612 g by mean-rate inversion. Only the latter gives 1/2,475 per year on the reconstructed mean curve.

### Remove sources and deaggregate at a common acceleration

```python
from ec_psha_2011 import save_deaggregations, load_deaggregations
from ec_psha_2011.plotting import bars
import matplotlib.pyplot as plt

reduced = full.select_zones(exclude_zones=[11])
area = full.area_only()                         # A_E from B_E
slab = area.select_zones(include_zones=[4, 5, 8, 11])
d = deaggregate(full, site=2, period=0.2, return_period=2475)
other = deaggregate(reduced, site=2, period=0.2, iml_g=d.iml_g)
print("Rate removed (%)", 100 * (1 - other.total_rate / d.total_rate))
print(d.contributions.groupby(["branch", "source"]).fraction.sum())
bars(d)
plt.show()

rows = (deaggregate(full, site=i, period=0.2, return_period=2475)
        for i in range(len(sites)))
path = save_deaggregations(rows, "results/deaggregation_B_E.h5")
print([row.total_rate for row in load_deaggregations(path)])
```

Select again from `full` to restore a zone. Pass either `include_zones` or `exclude_zones` to `calculate` to change the initial set. Retain at least one area source. A zone mask applies to all its magnitude and GMM branches. **Woo and its background stay fixed** because the catalogue model is independent of those polygons.

With `return_period` the default `basis="rate"` solves at 1/R. Use `basis="uhs"` for the weighted ordinate at a stored return period. To compare absolute rates before and after a change, pass `iml_g` alone. `d.rates` contains annual contributions by magnitude, distance and epsilon. `d.fractions` divides by the actual summed rate.

The defaults are 0.1 Mw, 5 km hypocentral distance and 0.25 ε with open tails. Use `distance="r_epi"` for epicentral distance. Supply increasing `mag_edges`, `distance_edges` or `epsilon_edges` to choose coarser bins. Check the returned edges for catch-all bins. The notebook demonstrates both distance conventions and 3D plots.

### Command line

```bash
python -m ec_psha_2011 --model B_E --sites examples/sites.csv --periods 0 0.2 1 --return-periods 475 2475 --deaggregate 0.2 --rp 2475 --hdf5 --out results/rock
```

Use `--site -61.50 10.65` for a single location or `--exclude-zones 11` for a sensitivity run. The output prefix controls the CSV and NPZ files and optional HDF5 archives. See `python -m ec_psha_2011 --help` for custom bins, a fixed acceleration and worker options.

## Validation

**Table 3. Direct inversion at the matched rock ordinates.** The two comparisons of area models with the 2011 spectra quantify the effect of including Woo. All six rows use the study-style ordinates.

| Model | Validation benchmark | RMS ln | Within 0.01 g |
|---|---|---:|---:|
| A | 2010 area-only spectra | 0.05699 | 149 / 211 |
| A | 2011 hybrid spectra | 0.08133 | 129 / 207 |
| B | 2011 hybrid spectra | 0.06369 | 120 / 207 |
| A_E | 2010 area-only spectra | 0.05070 | 183 / 211 |
| A_E | 2011 hybrid spectra | 0.07649 | 125 / 207 |
| B_E | 2011 hybrid spectra | 0.05435 | 179 / 207 |

Using mean-rate inversion against the same 2011 readings gives RMS ln of 0.07706 for B and 0.06593 for B_E. The maximum B_E difference is 0.01874 g for weighted ordinates and 0.28918 g for mean-rate inversion. The plotted values informed the experimental choices. They cannot establish predictive performance at other locations.

![Comparison of four models and the two published benchmarks](figures/05_validation_2475.png)

**Figure 2. Rock spectra at 2,475 years.** The area models are compared with the 2010 report in the upper row and the hybrids with the 2011 report in the lower row.

![Hybrid UHS and branch rates at the published accelerations](figures/09_hybrid_rates.png)

**Figure 3. B_E and the two hybrid definitions.** At each published acceleration the bars show the weighted branch rates divided by the target rate. The dashed horizontal line marks agreement.

<details>
<summary>Source zones, catalogue and deaggregation figures</summary>

![Source zones and the five GMM sets](figures/02_source_zones.png)

**Figure 4. Source polygons and GMM groups.** The zone numbers correspond to the [recurrence table](validation/results/zones.csv).

![Earthquake catalogue plotted by magnitude and focal depth](figures/03_catalogue.png)

**Figure 5. Catalogue from 1530 to June 2009.** Size denotes magnitude and colour denotes depth.

![Magnitude and distance contributions for the three sites](figures/06_deaggregation_rate.png)

**Figure 6. Deaggregation of SA(0.2 s) at 1/2,475 per year.** Each panel uses that model’s own mean-rate level. Compare the [weighted-ordinate results](figures/07_deaggregation_uhs.png).

![Port of Spain three-dimensional deaggregation](figures/10_port_deaggregation.png)

**Figure 7. B_E at Port of Spain.** Stacked colours show residual contributions to each magnitude and distance bin. The stored cubes retain the original resolution.

</details>

The [validation directory](validation/README.md) includes the source and catalogue audits, [site scores](validation/results/scores.csv), [annual-rate diagnostics](validation/results/branch_rates.csv) and [deaggregation checks](validation/results/deaggregation.csv). See the [report](docs/EC_NSHM_2011_pre_release_report.pdf) for assumptions, references, rejected alternatives and limitations.
