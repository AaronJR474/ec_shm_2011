# Port of Spain response spectra

From the checkout root run `python -m validation.port_of_spain`. It reads site 6 in the map-class, spectral and model tables and writes [Figure 4](../figures/12_port_of_spain.png) of the electronic supplement and the [coefficient table](../validation/results/port_of_spain_asce705.csv). The standalone [asce705_de.py](asce705_de.py) requires only NumPy. It is a repository tool, separate from the PSHA calculation.

```python
from tools.asce705_de import design_spectrum

s = design_spectrum(1.5055, 0.423, "D", [0, 0.2, 1, 3], tl=3)
print(s.fa, s.fv, s.sds, s.sd1)
print(s.design_g, s.mce_g)
```

The map intervals for PGA, 0.2 s and 1 s come from the Trinidad maps at 2,475 years. We treat the midpoints at 0.2 and 1 s as SS and S1 for illustration. The example assumes TL ≥ 3 s, so any such value produces the same curves through 3 s. Neither a local TL nor an assessed site class is available here. PGA does not enter the two-parameter calculation. The design value at zero period is 0.4 SDS. The 2005 edition uses MCE terminology.

## Checks against the MATLAB routine

The original script cites the earlier Chapter 9 numbering. We checked its equations against ASCE/SEI 7-05 §§11.4.3–11.4.6. For the Trinidad example, Class D requires interpolation from 0.4 to 0.5 g in Table 11.4-2. The earlier expression subtracted 0.75 g, giving Fv = 1.927 at 0.423 g. The proper lower abscissa is 0.4 g, giving 1.577. The correction concerns the illustrative code calculation. The PSHA models do not call this routine.

The Python implementation uses the two distinct table axes, including the end columns. This also resolves the shifted Class C and D Fv intervals, the upper Class D Fa interval and unreachable Class C and E cases. The MATLAB example with Class E, SS = 1.369 g and S1 = 0.914 g gives Fa = 0.9 and Fv = 2.4 from the tables. We evaluate the requested periods directly and include the decay proportional to 1/T² beyond TL. See the [tests](../tests/test_asce705.py).

The code assumes the general tabulated procedure applies. It does not determine site class, verify a mapped reference condition, select local code provisions or perform a site-specific analysis. Do not use the illustrative output for design.
