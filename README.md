# Astrometric inclinations for 367,260 Gaia DR4 single-lined binaries

**Karim Hawi**, independent researcher, Lexington, SC, USA

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25208722.svg)](https://doi.org/10.5281/zenodo.25208722)

Gaia's fourth data release (DR4, December 2026) gives spectroscopic orbits for hundreds of thousands of binary stars that have no astrometric orbit. If the spectroscopic period, eccentricity and periastron time are held fixed, the star's wobble on the sky becomes linear in four orbital constants. A simple least-squares fit of the public per-CCD epoch astrometry then gives, for each star, the orbital inclination, a lower limit on the companion's mass and a limit on how much light the companion emits.

I ran this fit on every DR4 single-lined spectroscopic binary brighter than G = 16 that is in the epoch-astrometry sample. This repository holds the code, the two research notes that describe the results, and their figures. The data are archived on Zenodo.

## Results

**1. A catalogue of 367,260 stars.** For the 261,466 stars where DR4 also publishes a combined astrometric–spectroscopic orbit, my photocentre sizes agree with DR4's to 1.6% and the inclinations to a median of 0.6°. The method independently recovers the black holes Gaia BH2 and Gaia BH4 and two neutron-star candidates. It finds no new black-hole candidate.

![Validation against DR4 inclinations, and the light ratio of the companions](figures/catalogue_overview.png)

*Left: inclinations from this fit against the published DR4 solutions. Right: a ratio near 1 means the companion emits no detectable light. A, B and C are the three K dwarfs below.*

**2. Three K dwarfs with dark 1.3–1.4 M☉ companions in 3–9 day orbits.** No single star, and no equal pair of main-sequence stars, of that mass would be this dark. The companions are massive white dwarfs or neutron stars.

| | Gaia DR4 source_id | G (mag) | Period (d) | Companion mass (M☉) |
|---|---|---|---|---|
| A | 1583774486095457664 | 12.75 | 4.951 | 1.38 (1.26–1.50) |
| B | 5996887295822366976 | 12.82 | 2.751 | 1.29 (1.21–1.38) |
| C | 2067788919214102528 | 12.52 | 9.084 | 1.32 (1.18–1.49) |

Others reported A and B independently in December 2026: A by V. Mathur ([Zenodo](https://doi.org/10.5281/zenodo.25104160)) and B by J. West-Roberts ([Skydex](https://github.com/macrogrants/skydex)). C is new. For C the inclination raises the DR4 minimum companion mass from 0.84 to 1.32 M☉.

**3. A "neutron-star candidate" that is really a triple.** DR4 shows TYC 6904-517-1 (Gaia DR4 6750320663707295104) as an F star with a 1.2 M☉ companion that adds almost no light, which would make that companion a neutron-star candidate. TESS shows shallow eclipses of a 0.91-day binary whose light is swamped by the F star, so the "dark" companion is a pair of M dwarfs. The 133 eclipse times follow an N-body prediction made from the Gaia orbit, including the jump in timing at the 2023 close passage, with no free parameters beyond a linear ephemeris.

![Eclipse timing of TYC 6904-517-1](figures/triple_eclipse_timing.png)

*Eclipse-time residuals (O − C) of the inner binary. The red curve is the N-body prediction from the Gaia outer orbit; the grey line is a linear ephemeris.*

**4. 68 new binary orbits.** A blind search of the epoch astrometry finds 68 binaries that have no orbit in any DR4 table. In each case the DR4 per-transit radial velocities confirm the orbit.

**5. The companion of the gamma-ray binary HESS J0632+057.** With the period fixed at the 317.3-day X-ray period, the Be star HD 259440 shows a wobble of about 0.1 mas in the DR4 epoch astrometry. For a Be star of 13.2–19 M☉ this gives a companion of 1.5 (+0.6/−0.5) M☉ in a nearly edge-on orbit, and 1.3 (+0.3/−0.2) M☉ when published SALT velocities are added. The detection is moderate: one of 170 ordinary stars near the target and two of 42 comparable Be stars elsewhere show as large a signal at that period. Orbits injected into those Be stars' data give a wobble as small as the observed one in 0.2% of cases for a 3 M☉ companion.

## Research notes

Three notes have been submitted to *Research Notes of the AAS*: the first two on 14 December 2026 and the third on 15 December 2026. On 16 December AAS returned the HESS J0632+057 note for exceeding the 1,500-word limit (abstract, text, captions, acknowledgments and references together), so on 17 December all three were trimmed to under 1,500 words. The LaTeX sources and PDFs in [`paper/`](paper/) are the trimmed versions.

1. *Astrometric Inclinations for 367,000 Gaia DR4 Single-lined Binaries, and Three K Dwarfs with 1.3–1.4 M☉ Dark Companions in 3–9 Day Orbits*: [PDF](paper/catalogue/catalogue.pdf)
2. *A Compact Hierarchical Triple Masquerading as a Neutron-star Candidate in Gaia DR4*: [PDF](paper/triple/triple.pdf)
3. *Gaia DR4 Astrometry Favours a Neutron-star-mass Companion in the Gamma-ray Binary HESS J0632+057*: [PDF](paper/grb/j0632.pdf)

## Data

The catalogue (CSV and Parquet), the column definitions, the validation report, the candidate tables and the triple's eclipse times and Gaia velocities are on Zenodo: **[doi:10.5281/zenodo.25208722](https://doi.org/10.5281/zenodo.25208722)** (CC BY 4.0).

## Repository layout

| Path | Contents |
|---|---|
| `bhsearch/` | Gaia DR4 access by HTTP range requests (`gdr4.py`), orbit models and fits (`orbit.py`) |
| `scripts/` | Catalogue pipeline: extraction, fixed-period fits, catalogue build, validation, candidate vetting, figures |
| `triple/scripts/` | TYC 6904-517-1: TESS light curves, eclipse timing, RV MCMC, N-body timing model (REBOUND), eclipse model, figure |
| `grb/` | HESS J0632+057: epoch download, fixed-period fits at the published orbits, vetting on comparison stars and Be stars, joint fit with velocities (dynesty), figure |
| `paper/` | The three research notes (LaTeX and PDF) |
| `figures/` | The figures shown above |

The code in `bhsearch/` and `scripts/` is the same as `code_snapshot.tar.gz` in the Zenodo record, and `triple/scripts/` is the same as the scripts in its `supplements.zip`.

## Running the code

Python 3.12 with the packages in `requirements.txt`. `bhsearch.gdr4` reads the public Gaia DR4 Parquet files directly from the Gaia CDN and caches them in `$BH_CACHE`. The triple scripts that read local DR4 tables use `$BHSEARCH_ROOT` (the folder that contains `bhsearch/`) and `$BH_DATA` (your local copy of the DR4 tables). The other scripts take their input and output folders as arguments. The `grb/` scripts read and write `data/grb/` inside the repository (not tracked); `grb/probe_grb.py`, `grb/fetch_groups.py` and `grb/be_list.py`, `be_survey.py`, `be_fetch.py` download what the others need, about 3 GB in all.

## Citing

Please cite the Zenodo record (see also [`CITATION.cff`](CITATION.cff)):

> Hawi, K. 2026, Astrometric inclinations for 367,260 Gaia DR4 single-lined spectroscopic binaries, with supporting data for two research notes (v1), Zenodo, doi:10.5281/zenodo.25208722

## Licence

The code is under the MIT licence ([`LICENSE`](LICENSE)). The research notes, figures and data are under CC BY 4.0.

## Acknowledgements

This work has made use of data from the European Space Agency (ESA) mission Gaia (https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC, https://www.cosmos.esa.int/web/gaia/dpac/consortium). Funding for the DPAC has been provided by national institutions, in particular the institutions participating in the Gaia Multilateral Agreement. This work also used TESS data obtained from the Mikulski Archive for Space Telescopes (MAST).
