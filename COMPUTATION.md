# Distance or Fornax? The 20 Mpc contrast in Type Ia supernova magnitudes and the Hubble constant

Evanthia Gkarampetian, Leandros Perivolaropoulos and Koralia Tzanni

## Which results to use

The article contains five figures and Tables I to V. The supplement contains Tables S1 to S5. The primary analysis uses the V00 network with no inverse distance ladder prior. A positive b is a fainter distant sample. A negative f is a brighter mean in the four Fornax hosts. Distance comparisons put an event exactly on the cut in the distant group. Probabilities in the machine-readable output are fractions unless a column explicitly identifies a percentage.

Start with README.md and run python fetch_inputs.py. Run python verify.py before regenerating any output. This checks every delivered file in SHA256SUMS, the numeric table entries, the projection identities, the new regressions, all 20 fits of H0 and selected text results. Running python fornax_lightcurves/verify_points.py repeats the Pantheon+ simulations for a Fornax shift with and without the two coverage terms. The latter command also reconstructs the host means, counts observed divisions and checks the rotation sample.

### Article and supplement map

| Location | Inputs or output files | Interpretation |
| --- | --- | --- |
| Sec. II and Fig. 1, Table S1 | revision/coverage_v00.csv, validation/hosts.csv | Each symbol counts a galaxy. Host means use stellar moduli tied to NGC 4258, while ordering gives precedence to Cepheids. The two means are the covariance-weighted estimates for 47 hosts. |
| Sec. II D, Fig. 2 and Table I | revision/one.csv, revision/profiles.csv, revision/tails.csv, revision/controls.csv | Use case V00 in one.csv, and stellar in controls.csv. The upper endpoint of each gap belongs to that partition. CSP and BayeSN include intervening flow distances. p20 is the fixed threshold test. pscan compares the maxima. pany20 tests the observed 20 Mpc gain anywhere. |
| Sec. III B | revision/distances.csv, revision/smooth.csv, validation/recovery.csv | The SN23 row injects a sharp step and records the fraction of scans returning the exact grouping. For finite width use the optimized midpoint and the full width between the two plateaus. |
| Sec. III C and Table II | revision/one.csv, validation/covariance_check.csv, revision/controls.csv, full_H0DN/inputs/released.csv | The internal names rebuilt and no5584 denote Refitted Cepheids and the omitted host. R22_joint allows correlations among the SH0ES light curves. V99 here is the original network in controls.csv. Its published goodness of fit is the Pantheon+ row in released.csv. |
| Other Table II rows and non-Gaussian tests | extensions/scan_checks.csv, validation/cluster_check.csv, validation/tail_check.csv | Use dual_hosts and coverage. For the last two rows select four_hosts with tau_0.05 or omit_SN. The t5 run changes only the independent calibrator errors. The rows labeled reference in scan_checks.csv are a shorter check with another seed. |
| Sec. IV A and Fig. 3 | extensions/event_overlap.csv, extensions/cohort_checks.csv, extensions/information.csv | Each row of Fig. 3 compares against the same distant sample. The information increment instead retains the original ten nearby calibrators. In information.csv the case omit_three_TRGB_Fornax retains SN 2012fr, leaving seven additions outside Fornax. |
| Sec. IV B, Fig. 4, Table III, Table S4 | revision/fixed20.csv, validation/fixed_cluster_difference.csv, robustness/models.csv, robustness/profiles.csv | The reference row in models.csv fits one Fornax offset. The coverage row there also allows offsets in Cepheid-only and TRGB-only hosts. The coverage row of scan_checks.csv fits only the two coverage terms. Figure 4 displays a restricted range. Simulation probabilities use the full search. |
| Sec. IV C and Fig. 5 | robustness/models.csv, revision/fixed20.csv | Panel (a) uses the Pantheon+ reference row in models.csv. Panel (b) uses the both row in fixed20.csv. They have different second parameters. Ellipses show increases 2.30 and 6.18 with host assignments fixed. The direct projection gives K = -0.30644, a contribution of +0.04023 mag for the joint estimate and +0.05746 mag for a pure cluster shift. |
| Sec. IV D and Sec. S3 | extensions/deletions.csv, robustness/subsets.csv, revision/fixed20.csv, revision/groups.csv | The all_4 scan in subsets.csv measures the gain from adding an offset to an existing step. prob_any_at_best uses the observed maximum and prob_any_at_F the smaller Fornax gain. In fixed20.csv omit_far3 and omit_six actually delete supernovae. The matched_abs field of groups.csv refers to a different experiment that keeps the objects and fits two offsets selected by the same rule in data and simulations. |
| Sec. IV E and Sec. S1 | matched22/hosts.csv, matched22/summary.csv, referee/paired.csv, paper_plan/operators.npz, validation/membership_check.csv | The common 22-event test compares both native and pooled orders. NGC 2442 alone crosses 20 Mpc between the V00 and pooled orders. The full network distance of 20.18 Mpc is diagnostic only. |
| Sec. IV F and Tables IV, S2 and S3 | fornax_lightcurves/events.csv, populations.csv and fits.csv | The three CSVs are in fornax_lightcurves. See its README.txt for the 49-event selection, the common 48-event mass comparison and both nonlinear terms. Native BayeSN excludes SN 1992A. |
| Sec. IV F, other comparisons | revision/paired_hosts.csv, revision/cohorts.csv, validation/common_weights.csv, validation/low_extinction.csv, revision/fixed20.csv | For low extinction use measured, low and low_FN. The six-object reddening test and the earlier three-host test both omit NGC 1380 from the group definition. The seven-event cluster fit is in robustness/models.csv. |
| Sec. V A and V B | revision/best_cells.csv, revision/joint_tests.csv, revision/fixed20.csv, validation/recovery.csv, ancillary/btfr_galaxies.csv | add_W_to_B tests a second Cepheid step with a simulated SN step. gravity20 uses a stronger past coupling, with new host assignments in each draw. Among the 118 rotation objects, count 17 <= D < 20 and group_18 = 1 for the common Ursa Major distance. |
| Sec. V C and Tables V and S5 | fornax_lightcurves/hubble.csv, revision/fixed20.csv, revision/expansion.csv, robustness/mixed.csv | Run python fornax_lightcurves/hubble.py. The cases common, fornax, physical, calibrator_bias and mixed correspond to the five rows. Only the second frees the cluster offset. Both free contributions in the last row are the persistent and calibrator-only terms. The H0 error is the upper displacement after transforming log10 H0. The independent expansion constraints and the free Hubble-flow mean change which data determine H0. |

In hubble.csv, T_planck uses the rounded Planck 2018 base LCDM reference 67.4 +/- 0.5 km/s/Mpc after each local fit. The shift column uses the unrounded one-mean fit in the same reduction. The last five columns apply to the Fornax offset alone. In particular k_eta is the ratio of the covariance between log10 H0 and the cluster offset to the variance of that offset. The units are inverse magnitudes. The script checks the constrained fit identity in S4 as well as an independent solution of the original compressed V00 data for Pantheon+ and SALT3.

### Frozen inputs and conventions

The release is https://github.com/StefCas789/H0DN/tree/cc0a4b9f36e65470d514f254a3c5cffa463fbd94. Its network matrices, flow observations, identifiers, source hashes and covariance arrays are under full_H0DN/inputs. The V00, V24, V22 and V23 suffixes identify Pantheon+, SALT3, CSP and BayeSN, respectively. A V00 prefix fixes the baseline network. The three SH0ES photometry arrays in revision/fits and the catalogue in revision/pantheon supply the individual data used in the checks. Their sources and hashes are pinned in upstream.json. The SH0ES release is https://github.com/PantheonPlusSH0ES/DataRelease. The supplementary flow-correction input is identified in revision/pantheon/provenance.json. The article bibliography identifies the photometric, stellar, galaxy mass, extinction and galaxy rotation sources.

The near and far flags are recomputed from stellar measurements. The original columns D and far of sn23/event_table.csv record an earlier ordering. The new fits use those catalogue columns only for covariates and to undo the previous distance scaling of mass. See the formula for logmass_z in fornax_lightcurves/check_fornax.py. The independent mass estimate is missing for SN 2007A. The 48 common events are identical in the last two regression rows.

Use revision/controls.csv for the original V99 comparison. The V99 and NGC4258 labels in revision/one.csv refer to auxiliary calculations with updated stellar data. Some scripts emit additional diagnostics. The mapping above specifies the rows used for the article.


### Checking and regenerating the figures

Run the checks in README.md on the unmodified archive first. On a working copy, use the following commands at the root.

    python short_paper/rebuild_figures.py
    python short_paper/verify_short.py
    python short_paper/verify_supplement.py

The first command replaces the five figure inputs in short_paper using the stored numerical outputs. Run pdfLaTeX on Plates.tex in short_paper to typeset the five figures as separate pages. The table checkers read only the archived row values in table_rows.json and do not need a manuscript or a LaTeX installation. 

### Repeating the analyses

The following sequence regenerates the principal numerical results in a separate working copy. Run each line in a new Python process from the root of that copy. The calculations use the archived inputs and can take considerably longer than the checks. The first two commands also accept --check for a short test. The next command takes the number of draws as an argument. Keep the indicated count for the published results. The primary FITS reader handles the supplied image arrays. After python fetch_inputs.py has populated the five measurement files, no additional package for reading FITS or further download is needed.

    python revision/scans.py
    python revision/controls_v00.py
    python revision/joint_v00.py 50000
    python revision/fixed.py
    python revision/selection.py
    python revision/coverage.py
    python revision/sensitivity.py
    python revision/flow_check.py
    python revision/expansion.py
    python referee/paired.py
    python matched22/scan.py
    python validation/refit.py
    python validation/cluster.py
    python validation/tails.py
    python validation/independent_reference.py
    python validation/membership.py
    python validation/audit.py
    python validation/hostplot.py
    python validation/recovery.py
    python extensions/checks_v00.py
    python extensions/groups.py
    python extensions/overlap.py
    python extensions/cohorts.py
    python extensions/information.py
    python extensions/diagnostics.py
    python extensions/coverage.py
    python extensions/selection.py
    python robustness/fornax.py
    python robustness/mixed.py
    python robustness/response.py
    python robustness/profiles.py
    python robustness/ellipse.py
    python robustness/matched_nulls.py
    python robustness/subsets.py
    python fornax_lightcurves/check_fornax.py --write
    python fornax_lightcurves/hubble.py --write
    python short_paper/rebuild_figures.py

The scripts specify random seeds. Differences in the numerical basis for nearly degenerate eigenvalues can change individual simulated draws between linear algebra libraries. Compare probabilities with their Monte Carlo sampling errors. The published values and checksums refer to the unmodified archive. Keep a clean copy for comparison.
