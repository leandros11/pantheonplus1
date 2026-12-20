Distance or Fornax? The 20 Mpc contrast in Type Ia supernova magnitudes and the Hubble constant
Evanthia Gkarampetian, Leandros Perivolaropoulos and Koralia Tzanni

These files contain the tests in Secs. IV F and V C, Tables IV and V and Tables S1 to S5. Use the commands below at the repository root after running python fetch_inputs.py.

    python fornax_lightcurves/check_fornax.py
    python fornax_lightcurves/verify_points.py
    python fornax_lightcurves/hubble.py

The first command matches SALT2 color, stretch and stellar mass to the V00 sample, checks the 49 matched events and repeats the fits by QR projection and full singular-value decomposition. The second repeats two 100000-draw simulations of the Pantheon+ scan, reconstructs the host means and counts the observed divisions. Use the --write option of the first command on a working copy to regenerate the three CSV files.

The included column of events.csv identifies the 49 objects in Table IV. The two z0MGS tests use the same 48 objects with both mass estimates. The older distance columns of sn23/event_table.csv do not define group membership. The analysis uses the V00 stellar distances. All seven Fornax events survive the cut on available properties. The near row in populations.csv includes the Fornax and other_near rows.

In fits.csv the physical row denotes the standard 55-event V00 design. The with_properties row restricts the standardized supernovae to the matched sample. The next three rows include color, stretch and the mass indicator. The nonlinear terms are a quadratic and a change of slope at x1 = -1, fitted separately. Columns b_only and f_only set the other amplitude to zero. The joint columns fit both. The sign of b is distant minus nearby. A negative f brightens the Fornax group. The standard errors condition on the selected group and measured covariates.

The third command refits all five Hubble constant models in each of four V00 reductions, compares QR and singular-value decompositions, and checks the compressed Pantheon+ and SALT3 solutions. Use --write on a separate copy to regenerate hubble.csv. Its cases common, fornax, physical, calibrator_bias and mixed correspond to the five rows of Table V. Only the fornax case fits a cluster offset. Both free contributions in the mixed case refer to the persistent change and the distant calibrator bias. H0 and sH0 are the fitted value and its upper one-standard-deviation displacement in km/s/Mpc. The shift is relative to the one-mean fit in the same reduction. T_planck uses the Planck 2018 base LCDM result 67.4 +/- 0.5 in the same units, only after the fit. The final five columns give the additional quantities for Table S5.
