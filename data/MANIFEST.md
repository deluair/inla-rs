# Daily industry returns

Source is the staged extract `/tmp/sota-data/ff49_daily_2000_2026.csv` of the [Kenneth R. French Data Library, 49 Industry Portfolios, daily returns](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html). October 2026 vintage by last observation. The staged file does not identify a download timestamp or weighting convention. Attribution and rights remain with the original providers.

The file contains 6,748 distinct, increasing trading dates from 20000103 through 20261030 and 50 columns including the YYYYMMDD date. The remaining 49 columns hold 330,652 decimal returns with no missing cells. No imputation, resampling or rounding. Reproduce the archive with `gzip -n -9 -c /tmp/sota-data/ff49_daily_2000_2026.csv > data/ff49_daily_2000_2026.csv.gz`.

| File | SHA-256 |
|---|---|
| ff49_daily_2000_2026.csv | b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951 |
| ff49_daily_2000_2026.csv.gz | 7669d89f280866be3adf11494b3d513ef830010a17d441eb26cf6433fa458817 |
