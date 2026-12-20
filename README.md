# Distance or Fornax?

**The 20 Mpc contrast in Type Ia supernova magnitudes and the Hubble constant**

Evanthia Gkarampetian, Leandros Perivolaropoulos and Koralia Tzanni

This branch contains the numerical analysis of the 20 Mpc division in the baseline Local Distance Network (V00). It compares the distance dependence of standardized Type Ia supernova absolute magnitudes with a common offset for supernovae in four Fornax hosts. It also evaluates the effect of five calibration choices on the local Hubble constant. Planck enters only the comparison after each fit.

## Find a result

| Question | Results |
| --- | --- |
| Which hosts and distances enter the sample? | [Stellar coverage](revision/coverage_v00.csv) and [host means](validation/hosts.csv) |
| What does the distance scan show? | [Main fits](revision/one.csv), [profiles](revision/profiles.csv) and [stellar controls](revision/controls.csv) |
| How does the result depend on Fornax and stellar coverage? | [Conditional scans](robustness/models.csv) and [selection tests](robustness/subsets.csv) |
| Do color, stretch and stellar mass account for the difference? | [Matched supernovae](fornax_lightcurves/events.csv) and [regressions](fornax_lightcurves/fits.csv) |
| How do the five assumptions about the Hubble flow affect H₀? | [All 20 fits, shifts and Planck comparisons](fornax_lightcurves/hubble.csv) |

Read [COMPUTATION.md](COMPUTATION.md) for a section-by-section guide, exact row names, simulation procedures, sources and full regeneration commands. Use the rows marked V00 in the baseline tables. Several directories contain alternative fits and earlier cross-checks. The four reductions share observations.

## Reproduce the checks

Use the `distance-or-fornax` branch or the commit identified in the paper. In a clean environment with Python 3.12, run these commands from the directory containing this file.

```sh
python -m pip install -r requirements.txt
python fetch_inputs.py
python verify.py
python fornax_lightcurves/verify_points.py
```

The first data command retrieves three SH0ES FITS arrays and two Pantheon+ tables, about 51 MB in total, directly from the original public releases. The URLs, sizes and SHA-256 digests are in [upstream.json](upstream.json). Files that already match are reused. The network matrices, covariance arrays, model outputs and figure inputs are included here. The remaining calculations run locally.

The verifier checks the file manifest, recomputes the calibration fits and compares the numerical rows of all ten tables with their underlying outputs. The last command also repeats two 100,000-draw Pantheon+ simulations. Keep one copy unchanged before regenerating numerical outputs. With the full computational supplement, all five source files are already included.

## Sources and interpretation

The matrices use [H0DN](https://github.com/StefCas789/H0DN/tree/cc0a4b9f36e65470d514f254a3c5cffa463fbd94). The additional measurements come from [Pantheon+ and SH0ES](https://github.com/PantheonPlusSH0ES/DataRelease/tree/82af1443540fa9e046c317545c9b93cbbad573f8) and the [low-redshift correction comparison](https://github.com/tjhoyt/panplus_CorrectedLowZ/tree/59ccc4bbee7764094840477f5fee7b00d44ed645). See the paper for the individual data sources, statistical assumptions and limitations. Please acknowledge the original data providers when reusing their measurements.

Positive distance contrasts mean that the more distant group is fainter. Negative Fornax offsets mean that the cluster events are brighter. The cluster was identified after inspection, so the conditional scans cannot by themselves establish an environmental cause.
