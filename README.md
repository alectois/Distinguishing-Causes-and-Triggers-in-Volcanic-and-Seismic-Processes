# Distinguishing Causes and Triggers in Volcanic and Seismic Processes

This repository provides the data, Python notebooks and results for two retrospective studies of volcanic unrest at Mount Etna (Italy) in May 2008 and Whakaari/White Island (New Zealand) in December 2019.

We use the Cause–Trigger algorithm to investigate which monitoring signals reflect a volcano’s prior state and which may indicate a trigger for a change in seismic activity. The algorithm assigns both roles from the data. Each assignment is a hypothesis that requires independent physical evidence.

## Explore the two case studies

You can inspect the figures and summary tables on GitHub without installing software. To [reproduce the analyses](#reproduce-the-analyses), use the two analysis notebooks with the supplied hourly data.

| Resource | Mount Etna | Whakaari/White Island |
| --- | --- | --- |
| Target | Positive anomalies in six-hour local earthquake counts | Positive anomalies in 5–15 Hz seismic amplitude |
| Hourly input | [Etna data, 905 rows](data/etna/etna_dataset.csv) | [Whakaari data, 1,826 rows](data/whakaari/whakaari_dataset.csv) |
| Analysis | [Etna notebook](notebooks/etna_cause_trigger.ipynb) | [Whakaari notebook](notebooks/whakaari_cause_trigger.ipynb) |
| Figures | [Target over time](figures/etna_effect_splits.png) · [HMML pairs](figures/etna_hmml_pair_stability_heatmap.png) | [Target over time](figures/whakaari_effect_splits.png) · [HMML pairs](figures/whakaari_hmml_pair_stability_heatmap.png) |
| Results | [Etna summary](results/etna_cause_trigger_summary.csv) · [Individual tests](results/etna_cause_trigger_interaction_diagnostics.csv) | [Whakaari summary](results/whakaari_cause_trigger_summary.csv) · [Individual tests](results/whakaari_cause_trigger_interaction_diagnostics.csv) |

### How to read the summaries

In either summary CSV, look for these entries in the `section` column.

- `split_grid` gives the start of the [testing interval](#reference-results) for each choice of minimum duration.
- `pair_stability` reports how often the algorithm returned each ordered pair. Read the `cause`, `trigger` and `value` columns together. One run can return both orderings.
- `bh_summary` gives the number of evaluable classification tests and the number of rejections before and after Benjamini–Hochberg (BH) adjustment for multiple testing.

**Etna.** In the `pair_stability` rows for Heterogeneous Minimum Message Length (HMML), find `Past local seismicity` as the cause and `Teleseismic-band RMS` (low-frequency ground motion) as the trigger. The value **11/12** means that this assignment recurred at 11 of the 12 maximum lag orders tested. The testing interval began about 19 hours after waves from the Wenchuan earthquake arrived, too late to test their immediate effect.

**Whakaari.** HMML assigned spectral contrast as the cause and 2–5 Hz tremor amplitude as the trigger in **11 of 36** runs. It returned the reverse ordering in **10 of 36** runs. All three testing intervals began after the eruption, so these associations describe post-eruptive unrest.

## Reproduce the analyses

### Installation

Use a fresh copy of the [reference version of the repository](https://github.com/alectois/Distinguishing-Causes-and-Triggers-in-Volcanic-and-Seismic-Processes/tree/20befea5301f7c89bbf9ebc2d3ec1837ef2f4d6e). **Keep the original results and figures for comparison.** The notebooks can overwrite these files.

- **Software.** Use Python 3.14, pip and Git. [requirements.txt](requirements.txt) lists the dependencies. Some package versions are unpinned.
- **Computing resources.** Both analyses run on a CPU without a GPU. Each case uses six hourly series over 264 hours plus a reference period.
- **Network access.** Installation requires access to the Python Package Index and the [University of Vienna HMML repository](https://git01lab.cs.univie.ac.at/a1106307/hmml). The analysis notebooks require no waveform downloads.

Open a terminal in the folder containing `requirements.txt`. Run the two commands for your system to create and activate a virtual environment.

| Terminal | Create | Activate |
| --- | --- | --- |
| Windows PowerShell | `py -3.14 -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |
| macOS or Linux | `python3.14 -m venv .venv` | `. .venv/bin/activate` |

In the same terminal, run these commands in order. They install the dependencies, including the study’s exact Git revision of HMML 1.3.2, and launch JupyterLab. Check that `pip check` reports no broken requirements before proceeding.

```sh
python -m pip install "hmml @ git+https://git01lab.cs.univie.ac.at/a1106307/hmml@4725976810fa0c0f2899b3a75e042cd28923f86a" -r requirements.txt jupyterlab
python -m pip check
python -m ipykernel install --sys-prefix --name volcano-ct --display-name "Python (volcano-ct)"
cd notebooks
python -m jupyter lab
```

### Run either notebook

1. Open `etna_cause_trigger.ipynb` or `whakaari_cause_trigger.ipynb` in JupyterLab and select **Python (volcano-ct)**. Keep `notebooks/` as the working directory so the notebook can locate the data and [source modules](src/).
2. Keep the default settings. Restart the kernel and run all cells in order. Each notebook reads its hourly CSV, selects the testing intervals, fits the models and saves the outputs.
3. In the new summary CSV, look for `execution` in the `section` column. The expected `error_count` is zero. Compare the output with the [reference results](#reference-results).
4. Repeat these steps in a fresh kernel for the other case. The two analyses are independent.

## Reference results

A **split** divides the case window into two intervals. For each possible split, the algorithm measures how far each interval’s mean target value lies from a fixed reference mean calculated over the preceding 14 days. It selects the split with the largest positive increase in that distance from the first interval to the second. Interaction testing uses the second interval.

For each distinct split, the workflow runs three methods (HMML, PCMCI and PCMCI+) at 12 maximum lag orders. The maximum lag order determines how many hours of past observations a model can use. PCMCI and PCMCI+ use Tigramite 5.2.10.1. PCMCI+ also considers same-hour links. A run can yield several tests or none.

| Case | Distinct splits | Runs | Evaluable F-tests | Rejections before BH | Rejections after BH |
| --- | ---: | ---: | ---: | ---: | ---: |
| Etna | 1 | 36 | 36 | 24 | 24 |
| Whakaari | 3 | 108 | 92 | 34 | 22 |

The `split_grid` rows should give the following start times. Minimum durations that select the same split share one set of model fits.

| Minimum length of second interval | Etna, 13 May 2008 (UTC) | Whakaari, 10 December 2019 (UTC) |
| --- | --- | --- |
| 36 or 48 hours | 02:00 | 19:00 |
| 60 hours | 02:00 | 13:00 |
| 72 hours | 02:00 | 01:00 |

### Output files

The [results folder](results/) contains three current exports per case. Each filename begins with `etna_cause_trigger_` or `whakaari_cause_trigger_`.

| Filename ending | Contents |
| --- | --- |
| `summary.csv` | Settings, split times, recurrence of each ordered pair, sensitivity tests, warnings and errors |
| `all_runs.csv` | One row per run, including returned pairs and reasons for stopping |
| `interaction_diagnostics.csv` | Individual candidates, test statistics, p-values and decisions |

**To identify returned pairs**, filter the interaction diagnostics for `f_test_rejected` equal to `True`. The `cause` field can contain a candidate even when the test is non-significant. The F-test assesses the interaction between a proposed trigger and the combined contribution of the other selected lagged terms. The algorithm ranks eligible causes separately.

Use `f_test_rejected_after_bh` to check significance after adjustment. Exclude the older files ending in `moderation_diagnostics.csv` to avoid counting the same tests twice.

All 144 runs completed without execution errors. All 48 HMML runs produced numerical warnings during predictor selection. The [Etna](results/etna_cause_trigger_all_runs.csv) and [Whakaari](results/whakaari_cause_trigger_all_runs.csv) run tables record `warning_count` and `error` separately.

The notebooks save PDF and PNG plots in [figures/](figures/).

## Inputs and settings

Each hourly input CSV contains a UTC timestamp (`time`), one target and five candidate predictors. Both targets measure positive departures from a rolling median after log transformation. A zero means that the measurement did not exceed this baseline. The 14-day reference period used for split selection is separate.

- **Etna.** The target (`local_event_rate_response`) uses six-hour earthquake counts. Predictors are seismicity in the 48 hours before those six hours, root mean square (RMS) ground velocity at 0.03–0.30 Hz, soil CO₂ concentration, pressure drop and precipitation.
- **Whakaari.** The target (`effect_tremor_5_15`) uses the hourly 90th percentile of 5–15 Hz seismic amplitude. Predictors are 2–5 Hz tremor amplitude, spectral contrast, daily change in relative vertical ground displacement, pressure drop and precipitation. Spectral contrast is the median of the preceding six hourly log amplitude ratios between the 4.5–8 and 8–16 Hz bands.

Both case windows contain all 264 hours. The reference periods contain 336 of 336 hours at Etna and 327 of 336 hours at Whakaari. The [case definitions](src/cause_trigger_cases.py) map CSV columns to analysis variables.

The **Configuration** section of each analysis notebook sets the following [analysis options](src/cause_trigger_workflow.py).

| Setting | Default and purpose |
| --- | --- |
| `EVENT_TIME` | Use the Wenchuan earthquake origin (12 May 2008, 06:28 UTC) for Etna and the eruption (9 December 2019, 01:11 UTC) for Whakaari. |
| `CASE_PRE_DAYS`, `CASE_POST_DAYS` | Seven days before the event hour and four days from that hour. |
| `REFERENCE_DAYS`, `REFERENCE_MIN_COVERAGE` | Require at least 90% coverage of the 14 days immediately before the case window. |
| `MIN_I1_LENGTH`, `MIN_I2_GRID` | Require at least 72 hours in the first interval. Test minima of 36, 48, 60 and 72 hours in the second. |
| `LAG_GRID` | Vary the length of the available predictor history from 1 to 12 hours. |
| `ALPHA` | Use a 5% significance level for classification. |
| `PCMCI_PC_ALPHA`, `PCMCI_PLUS_PC_ALPHA` | Use 0.20 and 0.01 for initial predictor selection in PCMCI and PCMCI+, respectively. |
| `COND_IND_TEST`, `PCMCI_ALPHA_LEVEL`, `PCMCI_FDR_METHOD` | Use robust partial correlation (`robust_parcorr`) and a 0.05 threshold after BH adjustment (`fdr_bh`) for lagged links. |
| `NEWEY_WEST_LAGS` | Use truncation lags of 6, 12 and 24 hours in the sensitivity tests. |
| `SAVE_RESULTS` | The default (`True`) writes three CSVs per case. Plotting cells save figures independently of this setting. |

## Rebuild the hourly data (optional)

To repeat preprocessing, run [etna_data.ipynb](notebooks/etna_data.ipynb) or [whakaari_data.ipynb](notebooks/whakaari_data.ipynb) from `notebooks/` with the same environment and default cache settings. Use a separate working copy, as these notebooks can replace the hourly CSVs.

The [Etna inputs](data/etna/) include the earthquake catalogue, EtnaGAS station 3C measurements and cached waveform and weather data. The [Whakaari inputs](data/whakaari/) include waveform, ground displacement and weather data. Some station queries and maps require network access. Fresh downloads may differ if providers revise observations.

## Data sources and licences

| Provider | Source data |
| --- | --- |
| INGV | [Italian National Seismic Network](https://doi.org/10.13127/SD/X0FXNH7QFY), [Mt. Etna Seismic Catalog 2000–2010](https://doi.org/10.13127/etnasc/2000_2010) and [EtnaGAS soil CO₂ measurements](https://doi.org/10.13127/etna/ecsf2002_2010) |
| GeoNet | [Seismic waveforms](https://doi.org/10.21420/G19Y-9D40) and [continuous GNSS time series](https://doi.org/10.21420/30F4-1A55) |
| Open-Meteo | [Historical weather data](https://open-meteo.com/en/docs/historical-weather-api) and [software citation](https://doi.org/10.5281/zenodo.7970649) |

The processed tables and caches derive from these sources. The cited INGV and [Open-Meteo data](https://open-meteo.com/en/terms) are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), subject to the terms in each source record. [GeoNet data](https://www.geonet.org.nz/policy) are available under [CC BY 3.0 New Zealand](https://creativecommons.org/licenses/by/3.0/nz/).

We acknowledge the New Zealand GeoNet programme and its sponsors NHC, Earth Sciences NZ, LINZ, NEMA and MBIE for providing the data used in this study.

## Software and citation

The [MIT License](LICENSE) covers the original code in this repository. Third-party components retain their own licences.

The method builds on [Hlaváčková-Schindler et al. (2025), *Cause or Trigger? From Philosophy to Causal Modeling*](https://doi.org/10.48550/arXiv.2504.01398). We adapted [cause_trigger.py](src/cause_trigger.py), [hmml_runner.py](src/hmml_runner.py) and [parameter_extraction.py](src/parameter_extraction.py) from [Rainer Wöß’s implementation, version 2](https://doi.org/10.5281/zenodo.15109084), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The adaptations include a separate reference period, alternative predictor selection methods and additional diagnostics.

The [MSc thesis](https://utheses.univie.ac.at/detail/83251) (University of Vienna, 2026) describes the case studies in detail. <!--When citing this work, include the repository revision and acknowledge the relevant software and data sources.-->
