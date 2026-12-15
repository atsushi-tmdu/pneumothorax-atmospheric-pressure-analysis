# Atmospheric pressure changes and unplanned admissions for spontaneous pneumothorax across Japan

This local audit candidate implements the study’s downstream conditional count methods independently. It targets software version 1.0.0 and includes artificial inputs. The research source files and their functions await separate permission for distribution. The supplied display commands generate examples from aggregate inputs. The study covers unplanned admissions from home with the documented J93.0/J93.1 case definition, with the main period from 1 April 2021 to 31 January 2024.

## Run the examples

Use CPython 3.13.7 and NumPy 2.5.2. From the repository root in an environment with that dependency installed, run the commands below. The dependency lock can be installed with `python -m pip install -r requirements.lock` in a new virtual environment using your permitted package source. The calculations run offline.

```sh
python -m unittest discover -s tests
python -m examples.make_inputs daily | python -m pressure_analysis daily - --output daily-result.json
python -m pressure_analysis display daily-result.json daily-display
python -m examples.make_inputs hourly | python -m pressure_analysis hourly - --output hourly-result.json
python -m pressure_analysis display hourly-result.json hourly-display
```

The daily example produces a count-ratio curve, its pointwise limits, histogram bin counts and a table of contrasts. The hourly example produces a comparison plot, a table of fitted effects and the support counts for the two 96-hour thresholds. SVG and CSV files go into new output directories. Output names must be unused. Example rows come from arithmetic patterns and a fixed random seed, with invented group labels and dates in 2035.

Two other commands exercise the profile sensitivities and exploratory daily models.

```sh
python -m examples.make_inputs profiles | python -m pressure_analysis profiles - --output profile-results.json
python -m examples.make_inputs daily-windows | python -m pressure_analysis daily-windows - --output daily-window-results.json
```

For a locally authorized analysis, replace `-` with a local JSON filename. Use the contract for the selected command and set `origin` to `authorized_local`. Each command returns aggregate JSON. Inspect model status, support, informative sets and admissions alongside each contrast. There is no network input or automatic data acquisition. The earlier standalone exposure and scalar examples also run with `python pressure.py` and `python linear_model.py examples/linear.json`.

## Models and inputs

| Command | Required upstream material | Calculations |
|---|---|---|
| `daily` | Unique, eligible site-days including zeros with signed daily fall, local civil date and count | Linear effect per 10 hPa, separate fall/rise slopes, three-knot spline relative to zero, pointwise intervals and nonlinear test. Optional supplied quartiles and histogram edges. |
| `profiles` | Primary, quality and location-history panels, with optional distance and station-tie panels. Eligibility flags and alternate counts must retain their accepted definitions. | Ten named results when all five panels are supplied, including individually linked, stable-support and extended-period views of the primary panel. |
| `daily-windows` | Qualified and aligned daily pressure summaries, 24/72/96-hour availability and previously frozen exposure calibration | Fourteen exploratory fits, including starting pressure, interaction, common samples and threshold comparators. Support at the contrast endpoints and four-member Holm adjustment. |
| `hourly` | Qualified station and sea-level pressure windows, available prior days, aligned temperature and a local opaque station group | Separate 24/48/72/96/120-reading fits, directional and unordered changes, fixed-duration falls, threshold definitions, matched-temperature contrasts, alternate station/week uncertainty, joint lag blocks. |

See the field definitions and methods before mapping a supplied dataset. [Input contracts and methods](METHODS.md) · [Machine-readable schemas](schemas/analysis-input.schema.json)

## Scope for the article

The public interface starts at authorized analysis-ready inputs. It implements the statistical portions of the daily and hourly analyses independently. Tests compared selected numerical functions with their fixed study versions on artificial inputs. The checks include the primary and sensitivity fits, all fourteen exploratory daily designs, and the hourly models for station and sea-level pressure. The V2.1 audit correction covers scalar confidence intervals when uncertainty is unavailable and joint validation of the 96-hour first- and any-start thresholds. Tests exercise the two corrections and retain the earlier artificial cases and dependency pins. A software test on artificial data does not establish the estimates in the article.

Figure 1 has a downstream spline calculation; its figure-specific binning and final layout need the accepted exhibit assets. Figure 2A–C has downstream exposure, fit and threshold-support calculations. The SVG examples illustrate the computed quantities. Article-quality Figures 1–2, Supplementary Figure S1, Tables 1–2 and S1–S3, and the electronic appendix still require their accepted generators and disclosure-cleared display data. There is no study-derived result file in this candidate. Clinical Table 1 uses the individually linked sample; count-only admissions cannot supply individual characteristics. The study's adopted age coding belongs to the restricted clinical preparation.

DPC records, extraction, the site-day panel, station assignments, and observation snapshots remain subject to their access agreements. An authorized user must supply the appropriate frozen DPC-derived input. Obtain historical JMA observations through the applicable JMA access terms, preserving the original observation version, station series, timestamps, quality flags and continuity decisions. The artificial clock examples start after these decisions. This package contains no JMA files or third-party runtime binaries.

Software citation details are in `CITATION.cff`. A version DOI has yet to be issued.

## License

Copyright (c) 2026 Atsushi Senda

The MIT License applies to the independent implementations, artificial data, tests, and documentation in this package that Atsushi Senda is authorized to license. Third-party materials retain their respective terms. DPC data use is governed by the applicable data-use agreements. [Full MIT License](LICENSE)
