# Eastern Caribbean Seismic Hazard Model (2011)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25607337.svg)](https://doi.org/10.5281/zenodo.25607337)

**[Interactive lookup page](https://aaronjr474.github.io/ec_shm_2011/)** · [Technical report](docs/EC_SHM_2011_report.pdf) · [Electronic supplement](docs/ec_shm_2011_scientific_validation.pdf) · [Site notebook](examples/examples.ipynb) · [Regional notebook](examples/ec_psha_deagg_full.ipynb) · [Model inputs](data/README.md) · [Validation](validation/README.md)

In Trinidad, Shepherd and Lynch (2003) reported a range of 0.64–1.21g for the 2,475-year spectral acceleration at 0.2s. Bozzoni et al. (2011, Table 9) reported 1.30–1.90g for the same period and probability of exceedance, alongside the earlier range. How much of this increase can we explain from the information available to us?

This project reconstructs the area-source model of EUCENTRE (2010) and the hybrid model of Lai et al. (2011). Lai et al. (2011) is the full report on the 2011 study and Bozzoni et al. (2011) is the journal paper. We cite the one from which each value, table or figure was taken. The project calculates horizontal hazard curves, 5%-damped uniform hazard spectra (UHS) and the contributions from individual sources, magnitudes, distances and ground-motion residuals. We started with the area sources to establish how much of the hazard was already present before including the catalogue-based calculation.

With this repository you can

- look up the spectra at 56,432 sites across the Eastern Caribbean, and the deaggregation on Trinidad and Tobago, Barbados, Grenada and Dominica, without installing anything
- calculate the hazard curves and UHS at any site in the region
- deaggregate the hazard by magnitude, distance, residual and source
- remove source zones, change the recurrence rates or apply site terms, and compare the results at the same acceleration
- calculate whole islands on a grid.

[![Hazard map of Trinidad and Tobago with the spectra at Port of Spain](figures/16_lookup_page.png)](https://aaronjr474.github.io/ec_shm_2011/)

**Figure 1. The interactive lookup page.** The map shows SA(0.2s) at 2,475 years for model B_E. The spectra beside it belong to the site marked in red. Basemap and coastline © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).

The [technical report](docs/EC_SHM_2011_report.pdf) explains how we reconstructed and tested the models. The [electronic supplement](docs/ec_shm_2011_scientific_validation.pdf) examines the earthquake catalogue, what constitutes a UHS and why a mapped value described as rock may already reflect site amplification. **These are research calculations.** We tested how closely we could reproduce the published results. The regional hazard has yet to be independently validated. Read Sections 5.3, 6.4 and 9 of the technical report before interpreting a site spectrum.

## Choose a model

**Table 1. Model definitions and XML inputs.** Select any model by ID or point `calculate` to a copy of its XML file. B_E is the default. It gives the closest overall match to the published hybrid ordinates under the historical comparison. The experimental choices were informed by those same observations.

| Model | Area sources | Catalogue-based seismicity |
|---|---|---|
| [A](ec_psha_2011/models/model_A.xml) | 15 zones, higher-precision Kanno coefficients, SZ1 point source at 19.1km | None |
| [A_E](ec_psha_2011/models/model_A_E.xml) | Printed Kanno coefficients, finite SZ1 line ruptures and 65 observed depths | None |
| [B](ec_psha_2011/models/model_B.xml) | A | Nearest-event depth fallback, all event years |
| [B_E](ec_psha_2011/models/model_B_E.xml) | A_E | Regional inverse-distance depth fallback, completeness screen on observed event rates |

Each area source has two upper magnitudes and five ground-motion branches. The hybrids use 65% area sources and two catalogue-based branches that follow Woo (1996), with 15% on the equations of Kanno et al. (2006) and 20% on those of Zhao et al. (2006). Both include background seismicity. **E** denotes the experimental reconstruction. The screen in B_E leaves the bandwidth, depth donors, local maximum magnitude and background fit unchanged. Both hybrids start with all 1,204 events. The [770-event reconstruction](data/ec_catalogue_1530_2009_declustered.csv) documents the area-source catalogue. The area rates come directly from the published recurrence parameters.

The [model files](ec_psha_2011/models/) control the active zone IDs, SZ1 geometry, Kanno coefficients, final weights and Woo choices. They use the [zone parameters](ec_psha_2011/data/source_zones/zone_parameters.csv), [polygons](ec_psha_2011/data/source_zones/source_zones.geojson), [ground-motion model (GMM) weights](ec_psha_2011/data/source_zones/gmpe_sets.xml) and [catalogue](ec_psha_2011/data/catalogue/ec_catalogue_1530_2009.csv). The XML schema is specific to this package. See [all 150 paths](validation/results/branches.csv) and the [Gutenberg–Richter table](validation/results/zones.csv). For a sensitivity study, copy a model XML and pass its path as `model`. A change in a numerical model setting or an active zone sets `modified=True`. The velocity is recorded separately.

![Source zones and the five GMM sets](figures/02_source_zones.png)

**Figure 2. Source polygons and GMM groups.** The zone numbers correspond to the [recurrence table](validation/results/zones.csv).

![Earthquake catalogue plotted by magnitude and focal depth](figures/03_catalogue.png)

**Figure 3. Catalogue from 1530 to June 2009.** Size denotes magnitude and colour denotes depth.

## Install and run

The repository is `ec_shm_2011`. The package that you import is `ec_psha_2011`. Use Python 3.12.

```bash
git clone https://github.com/AaronJR474/ec_shm_2011.git
cd ec_shm_2011
python -m venv .venv
# Activate with source .venv/bin/activate on Linux or macOS
# In Windows PowerShell use .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --no-deps openquake.engine==3.26.2
python -m pip install --no-deps -e .
python -m pip install jupyterlab ipykernel ipywidgets
python -m jupyter lab examples/examples.ipynb
```

The full download is about 860MB, of which the data of the lookup page take 716MB. To leave the page out, replace the first two lines with these.

```bash
git clone --filter=blob:none --no-checkout https://github.com/AaronJR474/ec_shm_2011.git
cd ec_shm_2011
git sparse-checkout set --no-cone "*" "!examples/outputs/regional/**"
git checkout main
```

The ground-motion equations come from hazardlib, which is part of the OpenQuake engine. The engine also lists GDAL as a dependency. Our calculations do not use it, so the commands above leave it out and `python -m pip check` reports it as missing. If you already have a compatible GDAL, `python -m pip install -e ".[examples,test]"` installs the package with the full engine.

Running the site notebook recomputes the examples and replaces the files in `examples/outputs/`. For a quick look without a calculation, load the stored spectra. Run the commands below from the repository root.

```python
from ec_psha_2011 import load_curves

q = load_curves("validation/results/B_E.npz")
print(q.spectra().query("site == 6 and return_period == 2475 and period == 0.2"))
```

### Calculate hazard at one or more sites

```python
from ec_psha_2011 import calculate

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
- **The default site condition follows the 2011 study** (`vs30=None` or `"rock"`). An explicit velocity in m/s activates the site terms. Use two numeric inputs for a comparison relative to a stated velocity.
- PGA is `0`. The 5%-damped defaults are PGA and SA at 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.75, 0.9, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75 and 3s. `STUDY_PERIODS` omits the added 0.075s. Some GMMs require interpolation between tabulated periods.
- Return periods default to 95, 475, 975 and 2,475 years. Accelerations are in g. Curves are annual exceedance rates. The direct solver evaluates spectra on first access. Use `solver="interpolate"` for a faster grid estimate. Out-of-range levels give `NaN`. Extend `levels` if needed.

### Which spectrum should I use?

**Table 2. Outputs from a hazard calculation.** Use the same definition for all cases being compared.

| Attribute | Meaning | Array order |
|---|---|---|
| `full.mean_rate` | Weighted annual exceedance rate at each `iml_g` | site, period, level |
| `full.weighted_sa` | Weighted branch accelerations at 1/R, used for the historical comparison | site, return period, period |
| `full.rate_uhs` | Inversion of the mean annual rate at 1/R | site, return period, period |
| `full.branch_uhs` | Individual branch accelerations | branch, site, return period, period |
| `full.effective_return_period_yr` | Reciprocal mean rate at the weighted acceleration | site, return period, period |

In A and A_E the two accelerations coincide. In B and B_E, averaging the branch accelerations generally gives a different annual exceedance rate at each period. The weighted spectrum therefore need not be a UHS. In B_E at Port of Spain, the 2,475-year weighted SA at 0.2s is 1.5355g. On the mean curve this acceleration has a return period of 1,715 years. **Use `rate_uhs` for the UHS at a stated annual rate.** At 1/2,475 per year the answer is 1.7612g.

### Deaggregate the hazard

Deaggregation shows which magnitudes, distances, residuals and sources produce the hazard at a site. The code below compares the four models at Port of Spain and draws Figure 4.

```python
import numpy as np
from ec_psha_2011 import calculate, deaggregate
from ec_psha_2011.plotting import summary_plot

port = (-61.50, 10.65)
cases, weighted = {}, {}
for model in ("A", "A_E", "B", "B_E"):
    q = calculate(port, model, periods=[0.2], return_periods=[2475])
    if model in ("B", "B_E"):             # 2011 weighted SA and its return period
        weighted[model] = q.weighted_sa.item(), q.effective_return_period_yr.item()
    cases[model] = deaggregate(q, period=0.2, return_period=2475,
                               mag_edges=np.linspace(4.5, 8.5, 21),
                               distance_edges=np.arange(0, 601, 20),
                               epsilon_edges=np.arange(-4, 4.1, 0.5))
summary_plot(list(cases.values()), "Port of Spain", weighted=weighted)
```

![Deaggregation of the four models at Port of Spain](figures/15_deaggregation_summary.png)

**Figure 4. Deaggregation of SA(0.2s) at 2,475 years at Port of Spain.** Each panel gives the acceleration with its true return period, the mean source with one standard deviation, the two modes, the share of each source and the contributions by magnitude, distance and residual. All four panels use the same axes.

In A and A_E, intraslab earthquakes account for 58% and 56% of the hazard, and the mean source is Mw 7.0 at about 100km. Including the catalogue-based branches moves the mean source to Mw 6.4 at about 76km in B_E. The Woo–Kanno branch then provides 70% of the hazard, although its weight is 15%.

`deaggregate` returns the full result for one model.

```python
import matplotlib.pyplot as plt
from ec_psha_2011.plotting import bars, source_bars

d = deaggregate(q, period=0.2, return_period=2475)
print(d.summary())
print(d.source_contributions())
bars(d)
source_bars(d)
plt.show()
```

![Port of Spain three-dimensional deaggregation](figures/10_port_deaggregation.png)

**Figure 5. B_E at Port of Spain with `bars`.** Stacked colours show the residual contributions to each magnitude and distance bin.

![Port of Spain contributions by zone and type](figures/11_source_contributions.png)

**Figure 6. Source contributions with `source_bars`.** The deep Woo–Kanno contribution is 63.33%. The largest area contribution is SZ11 at 14.63%. See the [fractions](validation/results/deaggregation/B_E_site6_rate_sources.csv) and the [mean and modal values](validation/results/deaggregation/B_E_site6_rate_summary.csv).

![Magnitude and distance contributions for the three sites](figures/06_deaggregation_rate.png)

**Figure 7. Magnitude and distance contributions at Dominica, Barbados and Port of Spain.** Each panel deaggregates SA(0.2s) at 1/2,475 per year, using that model’s own mean-rate level. The [same comparison at the weighted acceleration](figures/07_deaggregation_weighted_sa.png) is also available.

- **Acceleration.** With `return_period` the default `basis="rate"` solves at 1/R. Use `basis="weighted_sa"` for the weighted ordinate at a stored return period, or pass `iml_g` alone for a fixed acceleration.
- **Bins.** The default widths are 0.1 in moment magnitude, 5km in hypocentral distance and 0.25 in ε, with open residual tails. Supply increasing `mag_edges`, `distance_edges` or `epsilon_edges` to choose others. Check the returned edges for catch-all bins. Use `distance="r_epi"` for epicentral distance.
- **Results.** `d.rates` contains the annual contributions by magnitude, distance and epsilon. `d.fractions` divides them by the total rate.
- **Summary.** `d.summary()` gives the mean and population standard deviation before binning, then the modal magnitude–distance and magnitude–distance–epsilon cells with their bounds and fractions. The two modes can identify different distances.
- **Sources.** `source_bars(d)` groups the area zones by tectonic type. Each Woo branch is split by depth and includes the background once. All shares use the same denominator.
- **Model uncertainty.** `q.fractiles(site=0, period=0.2, iml_g=d.iml_g)` gives the spread of the logic-tree branches at a fixed acceleration. The [validation notes](validation/README.md#arrays-and-archives) explain the independent zone assumption.

### Remove sources and compare at the same acceleration

```python
from ec_psha_2011 import load_deaggregations, save_deaggregations

reduced = full.select_zones(exclude_zones=[11])
area = full.area_only()                         # A_E from B_E
slab = area.select_zones(include_zones=[4, 5, 8, 11])
d = deaggregate(full, site=2, period=0.2, return_period=2475)
other = deaggregate(reduced, site=2, period=0.2, iml_g=d.iml_g)
print("Rate removed (%)", 100 * (1 - other.total_rate / d.total_rate))

rows = (deaggregate(full, site=i, period=0.2, return_period=2475)
        for i in range(len(sites)))
path = save_deaggregations(rows, "results/deaggregation_B_E.h5")
print([row.total_rate for row in load_deaggregations(path)])
```

To compare absolute rates before and after a change, pass the same `iml_g` to both. Select again from `full` to restore a zone. Pass either `include_zones` or `exclude_zones` to `calculate` to change the initial set. Retain at least one area source. A zone mask applies to all its magnitude and GMM branches. **Woo and its background stay fixed** because the catalogue model is independent of those polygons.

### How much does the choice of zone rates matter?

All four XML files use `rates="published"` for the area sources. Lai et al. (2011, Table 5.7) give the coefficients used to reproduce the published spectra. The first cumulative count at Mw ≥ 4.5 is plotted at the class centre, 4.75 in most zones and 4.625 in SZ1. Moving the fitted line to the lower edges reduces the Gutenberg–Richter intercept by b/4, or b/8 for SZ1. The slope, upper magnitudes, 0.1 integration step and both Woo branches are unchanged.

```python
from ec_psha_2011 import calculate, zone_table

for convention in ("published", "class_edge"):
    q = calculate((-61.50, 10.65), "B_E", periods=[0.2],
                  return_periods=[2475], zone_rates=convention)
    print(q.spec.recurrence, q.modified, round(q.rate_uhs.item(), 4))
    print(zone_table(zone_rates=convention)[["zone", "a_value", "b_value", "rate_per_year"]])
```

At Port of Spain the 2,475-year UHS at 0.2s changes from **1.7612g to 1.7032g**. Across the 15 zones, the annual occurrence rate at Mw ≥ 4.5 falls from 19.91 to 12.71. For A_E the RMS ln against the 2010 area spectra rises from 0.0507 to 0.2100. We therefore retain the published coefficients and provide `class_edge` as a sensitivity. See [Supplement §§5.1–5.6](docs/ec_shm_2011_scientific_validation.pdf) and the [data and calculations](validation/recurrence/README.md).

Omit `zone_rates` to follow the XML. An explicit argument overrides the XML for that run. The output field `recurrence` records the convention. The class-edge option and changes to the zone parameter table set `modified=True`. The array `q.zone_rates` contains the individual hazard curves. Deaggregate the same result to carry the choice through to the source contributions.

### Command line

```bash
python -m ec_psha_2011 --model B_E --sites examples/sites.csv --periods 0 0.2 1 --return-periods 475 2475 --deaggregate 0.2 --rp 2475 --hdf5 --out results/rock
```

Use `--site -61.50 10.65` for a single location or `--exclude-zones 11` for a sensitivity run. Add `--zone-rates class_edge` to test the alternative recurrence. The output prefix controls the CSV and NPZ files and optional HDF5 archives. See `python -m ec_psha_2011 --help` for custom bins, a fixed acceleration and worker options.

## Calculate whole islands

The [regional notebook](examples/ec_psha_deagg_full.ipynb) runs the models at every land centre of a regular grid, from hazard curves to deaggregation.

1. Section 1.2 holds every setting: grid spacing, islands, periods, return periods, deaggregation targets and folders. Name islands or places, for example `places=["Dominica"]`. Curves and deaggregation can cover different islands.
2. Section 2 builds the grid on the [OpenStreetMap coastline](data/README.md#how-the-grid-was-made) and lists the places. At 450m there are 56,432 centres on 113 of 232 outlines. Section 3 estimates the storage.
3. Section 4 calculates the curves and UHS and then the deaggregation. Results already in the folder are checked and reused. You can stop at any time and add islands, models or targets later.
4. Section 4.1 exports one file per model into `UHS/` and `haz_curves/`. Section 4.2 writes the files of a lookup page.
5. Section 5 reads and draws any calculated location. Edit `locations` to choose others. The lookup returns the nearest centre on the same island and its distance from the requested coordinates. Use the [site notebook](examples/examples.ipynb) to calculate at an exact location.

![The 450m regional grid and details in Trinidad, Dominica and Barbados](figures/14_regional_grid.png)

**Figure 8. Calculation sites on the 450m grid.** The local panels show how the cell centres follow the coastline. Coastline © OpenStreetMap contributors.

**Table 3. Which function do I use?**

| Task | Function |
|---|---|
| Study one site or a few sites in detail, change Vs30 or remove sources | `calculate`, then `deaggregate` |
| Calculate many sites on land, from curves to deaggregation | `regional.run_grid` |
| Add deaggregation to a finished run | `regional.run_grid` with `targets`, or `regional.deaggregate_grid` |
| Read the results at a location | `regional.nearest_site`, then `regional.read_site` |
| Summarise the deaggregation in one figure | `plotting.summary_plot` |
| Write portable HDF5 files | `regional_export.export_region` |
| Write a lookup page | `regional_export.export_web` |

The same steps in a script:

```python
from ec_psha_2011.grid import land_grid, outlines
from ec_psha_2011.plotting import summary_plot
from ec_psha_2011.regional import nearest_site, read_site, run_grid
from ec_psha_2011.regional_export import export_region

if __name__ == "__main__":
    coast = "data/ec_coastlines.shp"
    sites, islands = land_grid(coast, 1000, fill_small=False)
    for part in run_grid(sites, "results/barbados", places="Barbados",
                         targets=[(0.2, 2475)], workers=8):
        print(part["stage"], part["part"], "/", part["parts"], part["status"])
    export_region("results/barbados", sites, places="Barbados")

    point = nearest_site(sites, outlines(coast)[0], -59.57, 13.12)
    view = read_site("results/barbados", point, period=0.2, return_period=2475)
    summary_plot(view, point["place"], folder="results/figures")
```

**Table 4. Files of a run.** The names are for B_E on Barbados. Every file also has `site_id`, `objectid` and `coords`, in WGS84 longitude and latitude.

| File | Contents |
|---|---|
| `UHS/UHS_B_E_barbados.h5` | `rate_uhs` and `weighted_sa` in g, and `effective_return_period_yr`, by site, return period and period |
| `haz_curves/haz_curves_B_E_barbados.h5` | `mean_rate` per year, by site, period and level |
| `deagg/barbados/deagg_B_E_SA0.2s_2475yr.h5` | `rates` per year, by site, magnitude, distance and epsilon, with `source_rate` by source and the `summary` of means and modes |

Open any of them with h5py to work with a whole island.

```python
import h5py

with h5py.File("results/barbados/UHS/UHS_B_E_barbados.h5") as f:
    j = list(f["return_periods_yr"][:]).index(2475)
    lon_lat, periods = f["coords"][:], f["periods_s"][:]
    spectra = f["rate_uhs"][:, j, :]          # site, period
```

**How it works.** Every site shares the same source and ground-motion sums, so we calculate them once. At 16 sites from Trinidad to Sombrero, the area curves match the direct solver to rounding, the Woo curves to within 10⁻⁷ and the spectral accelerations to within 10⁻⁵. These are relative differences. Deaggregation evaluates the sources again at the stored mean-rate level of each model. One pass serves all models and targets at a site. The [pilot checks](validation/results/regional_pilot.csv) compare it with single-site calculations in 144 cases.

**Storage.** At 450m the curves require about 2.82GB and the spectra and effective periods 415MB before compression. Twelve deaggregation targets for the four models on Trinidad and Tobago, Barbados, Grenada and Dominica give 1,581,600 rate cubes, or 137GB before compression and 21.6GB as stored. This repository contains the data of the lookup page. Run the notebook to obtain the full curves and rate cubes.

## Interactive lookup page

The [lookup page](https://aaronjr474.github.io/ec_shm_2011/) gives the results of the 450m run in a browser. Enter a latitude and longitude or tap the map. The page shows the nearest grid site and its distance from your location.

- The map covers PGA and SA at 22 periods for four return periods and four models. For B and B_E choose between the mean-rate UHS and the weighted acceleration of the 2011 study.
- Tick **Source zones** and click a zone to see its identifier, hypocentral depth, a and b values and maximum magnitudes, as in Table 3 of the technical report. Where zones overlap, the page lists each one.
- Tick **Earthquakes** to show the 1,204 events of the catalogue. The size of a circle gives the magnitude and its colour the depth. Point to or click an event for its date.
- The spectra show all four models at the site, with the true return period of the 2011 weighted acceleration below.
- The deaggregation is available inside the red outline, for PGA, SA(0.2s) and SA(1s) at 95, 475, 975 and 2,475 years.

All results on the page use the default site condition of the 2011 study. The page stores each magnitude, distance and residual bin to within 3% of its value and leaves out bins below 0.0005% of the hazard. Use the package for further calculations, an exact location or another Vs30.

`regional_export.export_web` makes the same page from your own run. It is a folder of static files. To view it on your computer, run `python -m http.server 8000` in that folder and open http://localhost:8000.

## Validation

![Area-only spectra at Dominica, Barbados and Port of Spain](figures/01_model_A.png)

**Figure 9. Model A and the 2010 area-only spectra.** Circles give the readings from EUCENTRE (2010), Figures 5.26, 5.28 and 5.30. The two curves correspond to 475 and 2,475 years. The acceleration axis is logarithmic. Periods use square-root spacing, with PGA at zero.

**Table 5. Comparison with the published spectra.** A and A_E are area-only under both benchmarks. The 2011 comparison for these two models shows how much of the discrepancy is present before we introduce the Woo branches.

| Model | Validation benchmark | Calculation | RMS ln | Within 0.01g |
|---|---|---|---:|---:|
| A | 2010 area-only spectra | Area UHS | 0.05699 | 149 / 211 |
| A_E | 2010 area-only spectra | Area UHS | 0.05070 | 183 / 211 |
| A | 2011 hybrid spectra | Area UHS | 0.08133 | 129 / 207 |
| A_E | 2011 hybrid spectra | Area UHS | 0.07649 | 125 / 207 |
| B | 2011 hybrid spectra | Weighted SA | 0.06369 | 120 / 207 |
| B_E | 2011 hybrid spectra | Weighted SA | 0.05435 | 179 / 207 |
| B | 2011 hybrid spectra | Mean-rate UHS | 0.07706 | 106 / 207 |
| B_E | 2011 hybrid spectra | Mean-rate UHS | 0.06593 | 129 / 207 |

The maximum B_E difference is 0.01874g for weighted SA and 0.28918g for the mean-rate UHS. Of 207 weighted ordinates, 116 are within 2%. Agreement to within 1–2% was not reached at every period. At the other 18 sites, 166 of 208 map intervals contain the B_E weighted acceleration, compared with 128 for B. The maps informed some of the choices and serve as a consistency check.

![Comparison of four models and the two published benchmarks](figures/05_validation_2475.png)

**Figure 10. Study reference spectra at 2,475 years.** The area models are compared with EUCENTRE (2010) in the upper row and the hybrids with Lai et al. (2011) in the lower row.

![Hybrid spectra and branch rates at the published accelerations](figures/09_hybrid_rates.png)

**Figure 11. B_E and the two aggregation methods.** At each published acceleration the bars show the weighted branch rates divided by the target rate. The dashed horizontal line marks agreement.

The [validation directory](validation/README.md) includes the source and catalogue audits, [site scores](validation/results/scores.csv), [annual-rate diagnostics](validation/results/branch_rates.csv) and [deaggregation checks](validation/results/deaggregation.csv), and explains how to rerun each calculation. For a quick check of the stored results, run `python validation/recurrence/src/verify.py`. See the [report](docs/EC_SHM_2011_report.pdf) for assumptions, rejected alternatives and limitations.

## What does rock mean in the 2011 maps?

Bozzoni et al. (2011, p. 2507) describe rock outcrops with an average Vs30 of 750–1,100m/s. Lai et al. (2011, §5.5.4) omit Kanno’s site term. In this equation the correction vanishes at approximately 280m/s for PGA, 258m/s at 0.2s and 321m/s at 1s. These are properties of the equation. We cannot assign a single site class to the study calculation or infer a regional bias from these velocities alone.

At Port of Spain the 2,475-year B_E UHS at 0.2s is 1.7612g under the study convention. Changing Kanno alone to 760m/s gives 1.1012g. Passing `vs30=760` to `calculate` activates the site terms across the applicable equations and gives 1.1094g. The [Kanno-only comparison](validation/recurrence/results/effects.csv) isolates the effect of that one assumption.

![Port of Spain mapped values, reconstructed UHS, MCE and design spectra](figures/12_port_of_spain.png)

**Figure 12. Using the same Trinidad map readings for three site classes.** Class B has unity coefficients in ASCE/SEI 7-05. Class A represents hard rock. In the illustrative Class D calculation the 1s design ordinate is 0.4447g compared with 0.2820g for Class B. This difference follows from the code factors. Applying them to a starting motion that already includes site amplification could count part of that effect twice.

See [Supplement Sections 3 and 3.1](docs/ec_shm_2011_scientific_validation.pdf) and the [Python calculation](tools/asce705_de.py). Run `python -m validation.port_of_spain` from the repository root to reproduce the figure and [coefficient table](validation/results/port_of_spain_asce705.csv). Class D is hypothetical. We assume TL ≥ 3s only to illustrate the plotted range. No site class or local TL is established by this example.

## References

The [technical report](docs/EC_SHM_2011_report.pdf) has the full list. These are the main sources. Copies marked with a file are in the [references folder](references/).

- Bozzoni, F. et al. (2011). [Probabilistic seismic hazard assessment at the Eastern Caribbean Islands](https://doi.org/10.1785/0120100208). *Bulletin of the Seismological Society of America*, 101(5), 2499–2521.
- EUCENTRE (2010). *Assessment and Mitigation of Seismic Risk in the Eastern Caribbean Region.* Pavia, Italy. [File](references/EUCENTRE_2010_Eastern_Caribbean_Seismic_Risk.pdf).
- Kanno, T. et al. (2006). [A new attenuation relation for strong ground motion in Japan based on recorded data](https://doi.org/10.1785/0120050138). *Bulletin of the Seismological Society of America*, 96(3), 879–897.
- Lai, C. G. et al. (2011). *Probabilistic Seismic Hazard Assessment in the Eastern Caribbean Islands.* EUCENTRE Research Report 2012/01, IUSS Press, Pavia, Italy. [File](references/Lai_et_al_2011_Eastern_Caribbean_Seismic_Hazard.pdf).
- Rampersad, A. (2016). *Deaggregation of Seismic Hazard in Trinidad.* Special Investigative Project, The University of the West Indies, St Augustine, Trinidad and Tobago. [File](references/Rampersad_2016_Deaggregation_of_Seismic_Hazard_in_Trinidad.pdf).
- Shepherd, J. B. and L. L. Lynch (2003). *Seismic hazard assessment and microzonation of Trinidad and Tobago.* Final report to the National Emergency Management Agency. Seismic Research Unit, The University of the West Indies.
- UWI Seismic Research Centre (2011). [Eastern Caribbean seismic hazard maps](https://uwiseismic.com/downloads/seismic-hazard-map/). Our [map index](data/maps/) lists them by island, ground-motion measure and return period.
- Woo, G. (1996). Kernel estimation methods for seismic hazard area source modeling. *Bulletin of the Seismological Society of America*, 86(2), 353–362.
- Zhao, J. X. et al. (2006). [Attenuation relations of strong ground motion in Japan using site classification based on predominant period](https://doi.org/10.1785/0120050122). *Bulletin of the Seismological Society of America*, 96(3), 898–913.

## Disclaimer

This project is provided “as is”, without warranties or guarantees of any kind. You use the software, data and results at your own risk. To the extent permitted by law, the authors and contributors accept no liability for loss of data, damage or other losses arising from the use, modification or distribution of this work.

We developed this reconstruction for research. The original EZ-FRISK project and modified KERFRACT code were unavailable. The results have not been established as suitable for structural design, engineering consultancy, or commercial hazard or risk assessments. They do not supersede the published maps or applicable standards.

You are responsible for assessing whether the calculations are appropriate for your intended use. Check your results independently against the published values for the same site, ground condition, oscillator period and return period. Where no equivalent reference exists, identify the result as unverified. Review and comply with all applicable licences, data-use agreements and third-party terms.

## Licence and attribution

The code, tests, notebooks, documentation, technical report, electronic supplement, figures and result tables produced for this project are licensed under the [GNU General Public License v3.0](LICENSE). The licence applies only to rights that the contributors hold.

Please credit Aaron Rampersad and the EC SHM 2011 contributors, state the version you used and cite the original studies for the model data:

> Rampersad, A. and EC SHM 2011 contributors (2026). *Eastern Caribbean Seismic Hazard Model (2011)*, version 0.6.1. Zenodo. https://doi.org/10.5281/zenodo.25607338

This DOI refers to version 0.6.1. The DOI [10.5281/zenodo.25607337](https://doi.org/10.5281/zenodo.25607337) always leads to the latest version. To cite the technical report alone, use

> Rampersad, A. (2026). *Reconstructing the 2011 Eastern Caribbean seismic hazard model.* Technical report. https://doi.org/10.13140/RG.2.2.13629.09448

The material below belongs to others and keeps its own terms.

- **Reports, articles and maps.** The EUCENTRE (2010) and Lai et al. (2011) reports, the journal articles and the UWI Seismic Research Centre maps. Lai et al. (2011) is © IUSS Press 2012. Check the terms of each document before you redistribute it. The catalogue, source-zone polygons and coefficient tables were transcribed or digitised from these publications. See the [data notes](data/README.md) for the origin of each file.
- **Coastline.** The [coastline](data/ec_coastlines.shp) and the simplified copy on the lookup page are © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The [data notes](data/README.md#how-the-grid-was-made) list our changes. If you publish an adapted coastline database, keep the attribution and use the same licence.
- **Basemaps.** The lookup page shows map tiles from OpenStreetMap and Esri World Imagery under their own terms. The basemaps in the figures use [Natural Earth](https://www.naturalearthdata.com/about/terms-of-use/) data, which are in the public domain.
- **Software.** Hazardlib is part of the [OpenQuake Engine](https://github.com/gem/oq-engine), under the [GNU Affero General Public License](https://github.com/gem/oq-engine/blob/master/LICENSE). You install it separately. The lookup page includes [Leaflet](https://leafletjs.com) 1.9.4 under the [BSD 2-Clause licence](ec_psha_2011/web/lib/LICENSE.txt). Other dependencies keep their own licences.
