# Model inputs and provenance

The [runtime inputs](../ec_psha_2011/data/) ship with the Python package. This directory preserves the original catalogue and spatial files for comparison. The model reads the normalised files.

**Table 1. Sources, units and coverage**

| Files | Description |
|---|---|
| [Original catalogue](2010_Earthquake_Catalogue_Eastern_Caribbean.csv) | Transcription of Lai et al., Appendix A, supplied in Latin-1. Data end in June 2009. The [UTF-8 calculation file](../ec_psha_2011/data/catalogue/ec_catalogue_1530_2009.csv) retains the 1,204 entries. A leading asterisk identifies an IPGH entry. Six flagged depths retain the corrections indicated in the report. |
| [Original zones](EUCENTRE_EASTERCARIBBEAN_SZ_WGS84.shp) | Supplied digitisation in WGS84. The [model polygons](../ec_psha_2011/data/source_zones/source_zones.geojson) combine SZ10A and SZ10B. Boundaries are approximate. |
| [Zone table](../ec_psha_2011/data/source_zones/zone_parameters.csv) | Depth and rake in km and degrees, whole-zone Gutenberg–Richter a and positive b, maximum magnitudes and [ground-motion groups](../ec_psha_2011/data/source_zones/gmpe_sets.xml). Top and bottom are indicative layer bounds. |
| [Kanno shallow](../ec_psha_2011/data/kanno_shallow.csv) and [deep](../ec_psha_2011/data/kanno_deep.csv) | Kanno et al. (2006), Tables 3–4. Period zero gives PGA. Sigma uses base-10 logs. The deep equation uses d = 0. |
| [Trinidad contours](TRINIDAD_RP2475_PGA_SA0P2_SA1_CONTOURS.shp) | Approximate polylines from the 2,475-year PNGs. VALUE is acceleration in g, TR is in years and NAME identifies PGA, coded as T = 0.01. Excluded from the calibration scores. |
| [Map readings](../validation/evidence/map_classes.csv) | Colour classes read from [UWI Seismic Research Centre maps](https://uwiseismic.com/downloads/seismic-hazard-map/). These can support interval checks only. |
| [Basemap](../ec_psha_2011/data/basemap/) | Simplified Natural Earth 1:10 million land for plotting. The coastline is too coarse for a site grid along an island boundary. |

For model data, cite EUCENTRE (2010), Bozzoni et al. (2011) and Lai et al. (2012/01). See the [technical report](../docs/EC_NSHM_2011_pre_release_report.pdf) for the source tables, equation references and adopted assumptions. Map credit goes to UWI-SRC and [Natural Earth](https://www.naturalearthdata.com/about/terms-of-use/).

The archive excludes the publications and original map images. The project has no assigned software licence. Third-party data and supplied digitisations retain their respective terms.
