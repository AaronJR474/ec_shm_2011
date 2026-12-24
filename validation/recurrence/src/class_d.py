"""Explicit 270m/s, all equations, for the illustrative comparison only."""

from factorial import OUT, SITES, calculate

q = calculate(
    list(SITES.values()), "B_E", periods=[0, 0.2, 1], return_periods=[2475], vs30=270
)
df = q.spectra()
df.site = df.site.map(dict(enumerate(SITES)))
df.to_csv(OUT / "class_d.csv", index=False)
print(df)
