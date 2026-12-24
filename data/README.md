# Model inputs and provenance

The [runtime inputs](../ec_psha_2011/data/) ship with the Python package. This directory preserves the original catalogue and spatial files for comparison. The model reads the normalised files.

**Table 1. Sources, units and coverage**

| Files | Description |
|---|---|
| [Original catalogue](2010_Earthquake_Catalogue_Eastern_Caribbean.csv) | Transcription of Lai et al. (2011), Appendix A, supplied in Latin-1. Data end in June 2009. The [UTF-8 calculation file](../ec_psha_2011/data/catalogue/ec_catalogue_1530_2009.csv) retains the 1,204 entries. A leading asterisk identifies an IPGH entry. Six flagged depths retain the corrections indicated in the report. |
| [Original zones](EUCENTRE_EASTERCARIBBEAN_SZ_WGS84.shp) | Supplied digitisation in WGS84. The [model polygons](../ec_psha_2011/data/source_zones/source_zones.geojson) combine SZ10A and SZ10B. Boundaries are approximate. |
| [Zone table](../ec_psha_2011/data/source_zones/zone_parameters.csv) | Depth and rake in km and degrees, whole-zone Gutenberg–Richter a and positive b, maximum magnitudes and [ground-motion groups](../ec_psha_2011/data/source_zones/gmpe_sets.xml). Top and bottom are indicative layer bounds. |
| [Kanno shallow](../ec_psha_2011/data/kanno_shallow.csv) and [deep](../ec_psha_2011/data/kanno_deep.csv) | Kanno et al. (2006), Tables 3–4. Period zero gives PGA. Sigma uses base-10 logs. The deep equation uses d = 0. |
| [Trinidad contours](TRINIDAD_RP2475_PGA_SA0P2_SA1_CONTOURS.shp) | Approximate polylines from the 2,475-year PNGs. VALUE is acceleration in g, TR is in years and NAME identifies PGA, coded as T = 0.01. Excluded from the calibration scores. |
| [Map readings](../validation/evidence/map_classes.csv) | Colour classes read from [UWI Seismic Research Centre maps](https://uwiseismic.com/downloads/seismic-hazard-map/). These can support interval checks only. |
| [Basemap](../ec_psha_2011/data/basemap/) | Simplified Natural Earth 1:10 million land for plotting. The coastline is too coarse for a site grid along an island boundary. |
| [Coastline](ec_coastlines.shp) | [OpenStreetMap](https://www.openstreetmap.org/copyright) coastline in WGS84, one closed line per island, with the fields `objectid`, `island` and `place`. Open Database License 1.0, © OpenStreetMap contributors. |
| [150m land grid](ec_shm_2011_grid_150m.h5) | Projected cell centres inside the coastline and 20 flagged interior points. This file contains coordinates only. |
| [2011 hazard maps](maps/) | Index of the 47 regional and island maps. The numerical validation uses the recorded colour intervals. |

## Which catalogue is used?

Both Woo branches start from the full 1,204-event Appendix A catalogue, including foreshocks and aftershocks (Lai et al., 2011, p. 68). B_E screens pre-completeness events when computing the observed rates. The bandwidth and depth calculations retain those events. Both B and B_E include the bounded Gutenberg–Richter background.

The [770-event catalogue](ec_catalogue_1530_2009_declustered.csv) and [event decisions](event_decisions.csv) document our reconstruction of the area-source selection. The windows flagged 437 events. We reinstated entries 37, 45 and 48 following the manual review in Table 5.2. We did not automatically restore every event above magnitude 6. The surviving event list is inferred. The original selection files were unavailable. The area models use the reported recurrence parameters directly. See the [electronic supplement](../docs/ec_shm_2011_scientific_validation.pdf), Sections 1 and 4.

## How the grid was made

The outlines come from the OpenStreetMap coastline for 10–19° N and 59–64° W, the map limits in the abstract of Lai et al. (2011). We prepared the file in four steps.

1. We restored the original latitudes. The working copy had been displaced to the south by a constant 0.0164527443°, or about 1.8km. The corrected vertices match OpenStreetMap to all seven decimal places.
2. We joined 203 open segments into 29 closed islands. No gap was closed across water.
3. We kept the 232 islands of at least 0.01km², which is one hectare. The 700 smaller rocks cover 1.2km² in total. Isla de Aves is not part of the study area and was removed.
4. We added names. `island` holds the OpenStreetMap name, with the usual English form for the larger islands. It is blank for unnamed islets. `place` groups the islands into the 16 places used to select sites, such as Trinidad and Tobago or St Vincent and the Grenadines. A place is a practical grouping and implies no position on sovereignty. Saint Martin includes Sint Maarten.

The [grid builder](../ec_psha_2011/grid.py) projects the outlines to a common WGS84 Transverse Mercator grid centred on 61.5° W, with scale factor 1, false easting 500,000m and false northing 0m. Candidate centres have coordinates (i + ½, j + ½) multiplied by the spacing. The program transforms those coordinates back to WGS84 and retains only centres strictly inside an outline. Sites are ordered by place and then by island, so every place occupies consecutive rows.

At 150m, 507,869 centres fall on land. Twenty small outlines contain no grid centre. Each has a point on its interior marked `on_grid=False`. Use only regular points if a constant lattice is required. When estimating area, account for partial cells at the coast. A grid point alone gives no information about the area of the cell on land.

Choose sites by name with `select_sites`.

```python
from ec_psha_2011.grid import land_grid, select_sites

sites, islands = land_grid("data/ec_coastlines.shp", 450, fill_small=False)
print(islands.groupby("place").sites.sum())
grenada = select_sites(sites, "Grenada")               # includes Carriacou and Petite Martinique
tobago = select_sites(sites, "Tobago")                 # one island
```

**Table 2. Land grid HDF5 fields**

| Group | Fields and units |
|---|---|
| `sites` | `site_id` is the zero-based grid row. `objectid` identifies the outline. `lon` and `lat` are WGS84 degrees. `x_m` and `y_m` are projected metres. `on_grid` flags regular centres. |
| `islands` | Outline identifier, island and place names, centroid in degrees, ellipsoidal area in km², site and regular-centre counts and first site row. All rows for one place, and for one outline within it, are contiguous. |
| Root attributes | Grid spacing and origin, projection WKT, study bounds, coordinate reference system, coastline digest, IDs of excluded records and the setting used for small outlines. |

Site IDs are local to a grid. When changing the resolution use coordinates or outline IDs to compare results across grids. The [regional notebook](../examples/ec_psha_deagg_full.ipynb) generates a separate regular grid at the spacing you choose. At 450m it has 56,432 centres on 113 of the 232 outlines. Decrease the spacing to resolve smaller outlines. The notebook adds no off-grid points at any spacing. The [report](../docs/EC_SHM_2011_report.pdf) describes the corresponding source inputs and limitations.

For model data cite EUCENTRE (2010), Lai et al. (2011) and Bozzoni et al. (2011). Refer to [UWI-SRC](https://uwiseismic.com/downloads/seismic-hazard-map/), [OpenStreetMap](https://www.openstreetmap.org/copyright) and [Natural Earth](https://www.naturalearthdata.com/about/terms-of-use/) for the maps, coastline and plotting basemap. The [licence notice](../NOTICE.md) distinguishes original project material from supplied datasets.
