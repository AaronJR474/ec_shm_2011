# Sensitivity records

These tables retain selected results from the investigations that informed the model choices. They are inputs to the discussion of alternatives. For the four current model definitions use the [direct validation scores](../../results/scores.csv). None of these CSV files is read by the production hazard integral.

**Table 1. Guide to the sensitivity evidence.** The six-point and grid estimates use interpolation. Rows from those investigations should not be substituted for the release’s direct solutions.

| File | What changed |
|---|---|
| [area_tests.csv](area_tests.csv) | 2010 area-only comparisons with the printed Kanno coefficients. Six-point interpolation. Includes SZ1 line and depth variants, the early SZ2 recurrence, mechanism choices and residual bounds. |
| [component_tests.csv](component_tests.csv) | Matched changes to Kanno, SZ1, the Woo kernel, support, background and depth. `RMS_W` and `RMS_R` are log RMS differences in SA from the readings in Lai et al. (2011), with higher-order grid inversion. The rate columns refer to fixed-PGA comparisons with Bozzoni et al. (2011), Figure 19. `Area_inv` is RMS ln in PGA at fixed rates. |
| [depth_screen.csv](depth_screen.csv) | Direct weighted and mean-rate comparisons, except the explicitly marked interpolated common-truncation sensitivity. Regional uses the same fallback for both depth groups. Split uses regional shallow and up to five nearest deep donors. |
| [depth_cases.csv](depth_cases.csv) | Screened alternatives by shallow/deep fallback. BB columns give Barbados Kanno, Zhao and weighted SA at 0.15 s and 2,475 years. |
| [withholding.csv](withholding.csv) | Mean absolute depth errors (km) and probability scores by site, GMM, depth group and test. Radius removes donors within the original radius. Block additionally excludes the target’s 100 km block. Time uses earlier events as donors. The block errors in the technical report are weighted by the number of targets in each overlapping site and GMM window. |
| [spread.csv](spread.csv) | Mean and bounding traces at 475 and 2,475 years. `sd_g` is the half-width. Calculated columns use the weighted standard deviation of the three final branch accelerations. |
| [plot_resolution.csv](plot_resolution.csv) | Apparent vertical plotting increments and distances to the nearest division. No adjustment of the published readings is made for scoring. |
| [paper_weights.csv](paper_weights.csv) | Direct A_E, Kanno and Zhao spectral ordinates with the branch weights of Lai et al. (2011) and Bozzoni et al. (2011). |
| [refinement.csv](refinement.csv) | Earlier interpolated Model B. `M05` and `mesh5` refine Woo to 0.05 Mw and 5 km. `area05` and `area1` refine the area calculation to 0.05 Mw and 1 km. |
| [initial_grid.csv](initial_grid.csv) and [hybrid_trials.csv](hybrid_trials.csv) | Earlier log–log interpolation studies. Regional IDW at an unsupported node used all same-class donors and no event screen. The version called B_E in older investigations had that unscreened fallback. The current B_E screens pre-completeness event rates. |

For the component tests, the printed Kanno, finite SZ1 line, empirical depths and nearest-event fallback form the common comparison for the kernel and background changes. `unitK` restores each event's kernel mass to the finite disk. `unitM` restores omitted magnitude probability within the interval. Neither is used in the four models.
