# Changes in 0.5.0rc1

This pre-release keeps the four IDs A, A_E, B and B_E.

- A and B retain the original source and GMM choices. A_E retains the printed Kanno coefficients, SZ1 line ruptures and empirical depths.
- B_E uses the full A_E area term, retains the regional inverse-distance depth fallback and screens pre-completeness event rates. The older unscreened sensitivity is recorded in [depth_screen.csv](validation/evidence/sensitivity/depth_screen.csv). To recover the physical settings of that sensitivity, copy [model_B_E.xml](ec_psha_2011/models/model_B_E.xml), change `screen_events` to `"false"` and pass the path to `calculate`.
- The default solver now evaluates the hazard integral at trial accelerations. `solver="interpolate"` reproduces the grid-based inversion. `STUDY_PERIODS` selects the 22 study measures. The new default also includes SA(0.075 s).
- `uhs` weights branch ordinates. `rate_uhs` inverts the mean annual rate. The deaggregation default with a return period is now `basis="rate"`. Specify `basis="uhs"` to deaggregate at the historical comparison level.
- XML files define the four models and the ground-motion sets. Use `from ec_psha_2011 import calculate` and the returned object's `spectra()`, `to_hdf5()` or `save()` methods.
- Explicit Vs30 values activate model-specific site terms. The notebook illustrates site and zone comparisons with fixed-acceleration deaggregation.
- The HDF5 and NPZ hazard readers verify model inputs. Archives saved under earlier schemas require recalculation.

