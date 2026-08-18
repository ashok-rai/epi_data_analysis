# Data

This directory contains the local data file used by the notebooks.

## Files

- `rki_merged_all_ages_ENG.csv` — RKI COVID-19 data for German states, used for the Hamburg regional analysis.

## Remote data

The notebooks load the Our World in Data (OWID) compact COVID-19 dataset directly from the public catalog:

```
https://catalog.ourworldindata.org/garden/covid/latest/compact/compact.csv
```

This keeps the repository small and avoids committing a large dataset.
