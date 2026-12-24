# Eastern Caribbean Seismic Hazard Model (2011)

[Technical report](docs/EC_SHM_2011_report.pdf) · [Electronic supplement](docs/ec_shm_2011_scientific_validation.pdf) · [Site calculations](examples/examples.ipynb) · [Regional grid](examples/ec_psha_deagg_full.ipynb) · [Model inputs](data/README.md) · [Validation](validation/README.md)

In Trinidad, Shepherd and Lynch (2003) reported a range of 0.64–1.21g for the 2,475-year spectral acceleration at 0.2s. Bozzoni et al. (2011, Table 9) reported 1.30–1.90g for the same period and probability of exceedance. How much of this increase can we explain from the information available to us?

This project reconstructs the area-source model of EUCENTRE (2010) and the hybrid model of Lai et al. (2011). It calculates horizontal hazard curves, 5%-damped uniform hazard spectra (UHS) and the contributions from individual sources, magnitudes, distances and ground-motion residuals. We started with the area sources to establish how much of the hazard was already present before including the catalogue-based calculation.

The [technical report](docs/EC_SHM_2011_report.pdf) explains how we reconstructed and tested the models. The [electronic supplement](docs/ec_shm_2011_scientific_validation.pdf) examines the earthquake catalogue, what constitutes a UHS and why a mapped value described as rock may already reflect site amplification. **These are research calculations.** We tested how closely we could reproduce the published results. The regional hazard has yet to be independently validated. Read Sections 4.3, 5.4 and 8 of the report before interpreting a site spectrum.

![Area-only spectra at Dominica, Barbados and Port of Spain](figures/01_model_A.png)

**Figure 1. Model A and the 2010 area-only spectra.** Circles give the readings from EUCENTRE Figures 5.26, 5.28 and 5.30. The two curves correspond to 475 and 2,475 years. The acceleration axis is logarithmic. Periods use square-root spacing, with PGA at zero.

## Choose a model

**Table 1. Model definitions and XML inputs.** Select any model by ID or point `calculate` to a copy of its XML file. B_E is the default. It gives the closest overall match to the published hybrid ordinates under the historical comparison. The experimental choices were informed by those same observations.

| Model | Area sources | Catalogue-based seismicity |
|---|---|---|
| [A](ec_psha_2011/models/model_A.xml) | 15 zones, higher-precision Kanno coefficients, SZ1 point source at 19.1km | None |
| [A_E](ec_psha_2011/models/model_A_E.xml) | Printed Kanno coefficients, finite SZ1 line ruptures and 65 observed depths | None |
| [B](ec_psha_2011/models/model_B.xml) | A | Nearest-event depth fallback, all event years |
| [B_E](ec_psha_2011/models/model_B_E.xml) | A_E | Regional inverse-distance depth fallback, completeness screen on observed event rates |

Each area source has two upper magnitudes and five ground-motion branches. The hybrids use 65% area, 15% Woo–Kanno and 20% Woo–Zhao. Both include background seismicity. **E** denotes the experimental reconstruction. The screen in B_E leaves the bandwidth, depth donors, local maximum magnitude and background fit unchanged. Both hybrids start with all 1,204 events. The [770-event reconstruction](data/ec_catalogue_1530_2009_declustered.csv) documents the area-source catalogue. The area rates come directly from the published recurrence parameters.

The [model files](ec_psha_2011/models/) control the active zone IDs, SZ1 geometry, Kanno coefficients, final weights and Woo choices. They use the [zone parameters](ec_psha_2011/data/source_zones/zone_parameters.csv), [polygons](ec_psha_2011/data/source_zones/source_zones.geojson), [GMM weights](ec_psha_2011/data/source_zones/gmpe_sets.xml) and [catalogue](ec_psha_2011/data/catalogue/ec_catalogue_1530_2009.csv). The XML schema is specific to this package. See [all 150 paths](validation/results/branches.csv) and the [Gutenberg–Richter table](validation/results/zones.csv). For a sensitivity study, copy a model XML and pass its path as `model`. A change in a numerical model setting or an active zone sets `modified=True`. The velocity is recorded separately.

## Install and run

The repository is named `ec_shm_2011`. The Python package and imports remain `ec_psha_2011`. Run the commands below from the repository root with Python 3.12. This installation uses hazardlib from the OpenQuake wheel. The full engine declares a native GDAL dependency. The calculations here run without the engine services or the GDAL Python bindings. With this lightweight installation, `python -m pip check` reports the engine’s unmet GDAL requirement. For a full engine environment with compatible GDAL already installed use `python -m pip install -e ".[examples,test]"` instead.

```bash
python -m venv .venv
# Activate with source .venv/bin/activate on Linux or macOS
# In Windows PowerShell use .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --no-deps openquake.engine==3.26.2
python -m pip install --no-deps -e .
python -m pip install jupyterlab ipykernel ipywidgets
python -m jupyter lab examples/examples.ipynb
```

Open the notebook in the environment where you installed the package. Running it recomputes the examples and replaces the files in `examples/outputs/`. For a quick look without reintegrating, load the archived spectra.

```python
from ec_psha_2011 import calculate, deaggregate, load_curves

q = load_curves("validation/results/B_E.npz")
print(q.spectra().query("site == 6 and return_period == 2475 and period == 0.2"))
```

### Calculate hazard at one or more sites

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

### Remove sources and deaggregate at a common acceleration

```python
from ec_psha_2011 import save_deaggregations, load_deaggregations
from ec_psha_2011.plotting import bars, source_bars
import matplotlib.pyplot as plt

reduced = full.select_zones(exclude_zones=[11])
area = full.area_only()                         # A_E from B_E
slab = area.select_zones(include_zones=[4, 5, 8, 11])
d = deaggregate(full, site=2, period=0.2, return_period=2475)
other = deaggregate(reduced, site=2, period=0.2, iml_g=d.iml_g)
print("Rate removed (%)", 100 * (1 - other.total_rate / d.total_rate))
print(d.summary())
print(d.source_contributions())
bars(d)
source_bars(d)
plt.show()

rows = (deaggregate(full, site=i, period=0.2, return_period=2475)
        for i in range(len(sites)))
path = save_deaggregations(rows, "results/deaggregation_B_E.h5")
print([row.total_rate for row in load_deaggregations(path)])
```

Select again from `full` to restore a zone. Pass either `include_zones` or `exclude_zones` to `calculate` to change the initial set. Retain at least one area source. A zone mask applies to all its magnitude and GMM branches. **Woo and its background stay fixed** because the catalogue model is independent of those polygons.

With `return_period` the default `basis="rate"` solves at 1/R. Use `basis="weighted_sa"` for the weighted ordinate at a stored return period. To compare absolute rates before and after a change, pass `iml_g` alone. `d.rates` contains annual contributions by magnitude, distance and epsilon. `d.fractions` divides by the actual summed rate.

The default bins have widths of 0.1 in moment magnitude, 5km in hypocentral distance and 0.25 in ε, with open residual tails. Use `distance="r_epi"` for epicentral distance. Supply increasing `mag_edges`, `distance_edges` or `epsilon_edges` to choose coarser bins. Check the returned edges for catch-all bins. The notebook demonstrates both distance conventions and 3D plots. The final section reproduces the Port of Spain design spectra.

`d.summary()` reports the mean and population standard deviation before binning, then the modal magnitude–distance and magnitude–distance–epsilon cells with their bounds and fractions. The two modes can identify different distances. In `source_bars(d)` the area zones are grouped by tectonic type. Each Woo branch is split by depth and includes background once. All shares use the same denominator.

To examine model uncertainty at a fixed acceleration, call `full.fractiles(site=2, period=0.2, iml_g=d.iml_g)`. The [validation notes](validation/README.md#arrays-and-archives) explain the independent zone assumption.

### Command line

```bash
python -m ec_psha_2011 --model B_E --sites examples/sites.csv --periods 0 0.2 1 --return-periods 475 2475 --deaggregate 0.2 --rp 2475 --hdf5 --out results/rock
```

Use `--site -61.50 10.65` for a single location or `--exclude-zones 11` for a sensitivity run. Add `--zone-rates class_edge` to test the alternative recurrence. The output prefix controls the CSV and NPZ files and optional HDF5 archives. See `python -m ec_psha_2011 --help` for custom bins, a fixed acceleration and worker options.

## Regional hazard curves, UHS and deaggregation

The [regional notebook](examples/ec_psha_deagg_full.ipynb) runs **all four models at every regular land centre**. Open it in the repository or its `examples` folder. It locates the adjacent package even when the enclosing folder has a different name.

1. Section 1.2 holds every setting: grid spacing, islands, periods, return periods, deaggregation targets and folders. Name islands or places, for example `places=["Dominica"]`. Curves and deaggregation can cover different islands.
2. Section 2 builds the grid on the [OpenStreetMap coastline](data/README.md#how-the-grid-was-made) and lists the places. At 450m there are 56,432 centres on 113 of 232 outlines. Section 3 estimates the storage.
3. Section 4 calculates the curves and UHS and then the deaggregation. Results already in the folder are checked and reused. You can stop at any time and add islands, models or targets later.
4. Section 4.1 exports one file per model into `UHS/` and `haz_curves/`. Section 4.2 writes the files of the lookup page.
5. Section 5 reads and draws any calculated location. Edit `locations` to choose others. The lookup returns the nearest centre on the same island and its distance from the requested coordinates. Use the [site notebook](examples/examples.ipynb) to calculate at an exact location.

**Table 3. Which function do I use?**

| Task | Function |
|---|---|
| Study one site or a few sites in detail, change Vs30 or remove sources | `calculate`, then `deaggregate` |
| Calculate many sites on land, from curves to deaggregation | `regional.run_grid` |
| Add deaggregation to a finished run | `regional.run_grid` with `targets`, or `regional.deaggregate_grid` |
| Read the results at a location | `regional.nearest_site`, then `regional.read_site` |
| Summarise the deaggregation in one figure | `plotting.summary_plot` |
| Write portable HDF5 files | `regional_export.export_region` |
| Write the lookup page | `regional_export.export_web` |

```python
from ec_psha_2011.grid import land_grid, outlines
from ec_psha_2011.plotting import summary_plot
from ec_psha_2011.regional import nearest_site, read_site, run_grid

if __name__ == "__main__":
    coast = "data/ec_coastlines.shp"
    sites, islands = land_grid(coast, 1000, fill_small=False)
    for part in run_grid(sites, "results/barbados", places="Barbados",
                         targets=[(0.2, 2475)], workers=8):
        print(part["stage"], part["part"], "/", part["parts"], part["status"])

    point = nearest_site(sites, outlines(coast)[0], -59.57, 13.12)
    view = read_site("results/barbados", point, period=0.2, return_period=2475)
    summary_plot(view, point["place"], folder="results/figures")
```

**How it works.** Every site shares the same source and ground-motion sums, so we calculate them once. At 16 sites from Trinidad to Sombrero, the area curves match the direct solver to rounding, the Woo curves to within 10⁻⁷ and the spectral accelerations to within 10⁻⁵. These are relative differences. Deaggregation evaluates the sources again at the stored mean-rate level of each model. One pass serves all models and targets at a site. The [pilot checks](validation/results/regional_pilot.csv) compare it with single-site calculations in 144 cases.

**Storage.** At 450m the curves require about 2.82GB and the spectra and effective periods 415MB before compression. Twelve deaggregation targets for the four models on Trinidad and Tobago, Barbados, Grenada and Dominica give 1,581,600 rate cubes, or 137GB before compression. The finished files take 21.6GB. The repository does not contain island-wide results.

**Lookup page.** `export_web` writes a static page to `examples/outputs/regional` with a hazard map, spectra and deaggregation for each site. To view it, run `python -m http.server 8000` in that folder and open http://localhost:8000. The page reads part of a file at a time, so it needs no server code. At 450m, with 12 targets for the four places above, it takes 716MB. GitHub Pages accepts up to 1GB.

To publish it, choose **Settings → Pages → Source: GitHub Actions** in the repository and push the folder to the main branch. The [workflow](.github/workflows/pages.yml) publishes only this folder. You can also start it from the Actions tab. Git ignores anything else in the folder. It keeps every version of the page files, so commit them once the results are final.

See the [regional file layout and lookup example](validation/README.md#regional-output) to read an individual spectrum or summary without loading all the cubes.

## Validation

Start with `python validation/recurrence/src/verify.py` from the repository root to check the archived regressions, source curves, earthquake counts and the four recurrence and Kanno combinations. This uses the saved results. The [validation guide](validation/README.md) explains how to rerun each calculation.

**Table 4. Comparison with the published spectra.** A and A_E are area-only under both benchmarks. The 2011 comparison for these two models shows how much of the discrepancy is present before we introduce the Woo branches.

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

The maximum B_E difference is 0.01874g for weighted SA and 0.28918g for the mean-rate UHS. Of 207 weighted ordinates, 116 are within 2%. We did not achieve the 1–2% objective at every period. At the other 18 sites, 166 of 208 map intervals contain the B_E weighted acceleration, compared with 128 for B. The maps informed some of the choices and serve as a consistency check.

![Comparison of four models and the two published benchmarks](figures/05_validation_2475.png)

**Figure 2. Study reference spectra at 2,475 years.** The area models are compared with the 2010 report in the upper row and the hybrids with the 2011 report in the lower row.

![Hybrid spectra and branch rates at the published accelerations](figures/09_hybrid_rates.png)

**Figure 3. B_E and the two aggregation methods.** At each published acceleration the bars show the weighted branch rates divided by the target rate. The dashed horizontal line marks agreement.

<details>
<summary>Source zones, catalogue and deaggregation figures</summary>

![Source zones and the five GMM sets](figures/02_source_zones.png)

**Figure 4. Source polygons and GMM groups.** The zone numbers correspond to the [recurrence table](validation/results/zones.csv).

![Earthquake catalogue plotted by magnitude and focal depth](figures/03_catalogue.png)

**Figure 5. Catalogue from 1530 to June 2009.** Size denotes magnitude and colour denotes depth.

![Magnitude and distance contributions for the three sites](figures/06_deaggregation_rate.png)

**Figure 6. Deaggregation of SA(0.2s) at 1/2,475 per year.** Each panel uses that model’s own mean-rate level. Compare the [weighted-ordinate results](figures/07_deaggregation_weighted_sa.png).

![Port of Spain three-dimensional deaggregation](figures/10_port_deaggregation.png)

**Figure 7. B_E at Port of Spain.** Stacked colours show residual contributions to each magnitude and distance bin. The stored cubes retain the original resolution.

![Port of Spain contributions by zone and type](figures/11_source_contributions.png)

**Figure 8. Source contributions at the same 1.7612g threshold.** The deep Woo–Kanno contribution is 63.33%. The largest area contribution is SZ11 at 14.63%. [View the fractions](validation/results/deaggregation/B_E_site6_rate_sources.csv) and [mean and modal values](validation/results/deaggregation/B_E_site6_rate_summary.csv).

![The 450m regional grid and details in Trinidad, Dominica and Barbados](figures/14_regional_grid.png)

**Figure 9. Calculation sites on the 450m grid.** The local panels show how the cell centres follow the coastline. Coastline © OpenStreetMap contributors.

</details>

The [validation directory](validation/README.md) includes the source and catalogue audits, [site scores](validation/results/scores.csv), [annual-rate diagnostics](validation/results/branch_rates.csv) and [deaggregation checks](validation/results/deaggregation.csv). See the [report](docs/EC_SHM_2011_report.pdf) for assumptions, references, rejected alternatives and limitations.

## What does rock mean in the 2011 maps?

Bozzoni et al. (2011, p. 2507) describe rock outcrops with an average Vs30 of 750–1,100m/s. Lai et al. (2011, §5.5.4) omit Kanno’s site term. In this equation the correction vanishes at approximately 280m/s for PGA, 258m/s at 0.2s and 321m/s at 1s. These are properties of the equation. We cannot assign a single site class to the study calculation or infer a regional bias from these velocities alone.

At Port of Spain the 2,475-year B_E UHS at 0.2s is 1.7612g under the study convention. Changing Kanno alone to 760m/s gives 1.1012g. Passing `vs30=760` to `calculate` activates the site terms across the applicable equations and gives 1.1094g. The [Kanno-only comparison](validation/recurrence/results/effects.csv) isolates the effect of that one assumption.

![Port of Spain mapped values, reconstructed UHS, MCE and design spectra](figures/12_port_of_spain.png)

**Figure 10. Using the same Trinidad map readings for three site classes.** Class B has unity coefficients in ASCE/SEI 7-05. Class A represents hard rock. In the illustrative Class D calculation the 1s design ordinate is 0.4447g compared with 0.2820g for Class B. This difference follows from the code factors. Applying them to a starting motion that already includes site amplification could count part of that effect twice.

See [Supplement Sections 3 and 3.1](docs/ec_shm_2011_scientific_validation.pdf) and the [Python calculation](tools/asce705_de.py). Run `python -m validation.port_of_spain` from the repository root to reproduce the figure and [coefficient table](validation/results/port_of_spain_asce705.csv). Class D is hypothetical. We assume TL ≥ 3s only to illustrate the plotted range. No site class or local TL is established by this example.

## References

The [references folder](references/) contains the [2010 area-source report](references/EUCENTRE_2010_Eastern_Caribbean_Seismic_Risk.pdf), the [2011 hybrid assessment](references/Lai_et_al_2011_Eastern_Caribbean_Seismic_Hazard.pdf) and the Special Investigative Project on [deaggregation of seismic hazard in Trinidad](references/Rampersad_2016_Deaggregation_of_Seismic_Hazard_in_Trinidad.pdf) by Rampersad (2016). The [map index](data/maps/) lists the regional and island maps by ground-motion measure and return period.

See [Bozzoni et al. (2011)](https://doi.org/10.1785/0120100208) for the published source-specific hazard curves and the [technical report](docs/EC_SHM_2011_report.pdf) for the full list of references.

The project licences cover our original work. Check the [publication and map notices](references/README.md#reuse) before redistributing the supplied material.

## Disclaimer

This project is provided “as is”, without warranties or guarantees of any kind. You use the software, data and results at your own risk. To the extent permitted by law, the authors and contributors accept no liability for loss of data, damage or other losses arising from the use, modification or distribution of this work.

We developed this reconstruction for research. The original EZ-FRISK project and modified KERFRACT code were unavailable. The results have not been established as suitable for structural design, engineering consultancy, or commercial hazard or risk assessments. They do not supersede the published maps or applicable standards.

You are responsible for assessing whether the calculations are appropriate for your intended use. Check your results independently against the published values for the same site, ground condition, oscillator period and return period. Where no equivalent reference exists, identify the result as unverified. Review and comply with all applicable licences, data-use agreements and third-party terms.

## Licence

The original project documentation, technical report, figures and original result tables are available under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Credit Aaron Rampersad and the contributors to *Eastern Caribbean Seismic Hazard Model (2011)*, identify the version you used, link to the licence and indicate any changes. The research disclaimer describes the limitations of the calculations.

The software, including executable notebook code, retains the [GNU General Public License v3.0](LICENSE). Third-party publications, source datasets, maps and dependencies retain their own terms. See [licensing and attribution](NOTICE.md).
