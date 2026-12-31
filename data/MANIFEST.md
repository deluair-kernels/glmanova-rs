# Empirical inputs

VERIFIED 2026-12-31. SHA-256 values cover file bytes, including headers.

| File | Vintage | Data rows | Columns | SHA-256 |
|---|---|---:|---:|---|
| sipp1991_401k.csv | 1991 | 9,915 | 14 | d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4 |
| ff49_daily_2000_2026.csv.gz | 2000-01-03 to 2026-10-30 | 6,748 | 50 | 4b5dd7b4c462be3d6f3131b9f1a3b4563fd28957fe627153d5fbd0730b926d33 |

* The staged SIPP CSV is unchanged. All values and field names in order matched pandas.read_stata on the [1991 SIPP 401(k) replication file](https://raw.githubusercontent.com/VC2015/DMLonGitHub/master/sipp1991.dta) (SHA-256 1123d5f0abf6adae1d8e200f756d2a22b0ce0ce30cb228e69342a0098e57b4b2). See also [DoubleML's description](https://docs.doubleml.org/stable/api/generated/doubleml.datasets.fetch_401K.html).
* The staged FF49 CSV (SHA-256 b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951) was compressed with gzip -n. The date index, headers and all 330,652 values matched the first (value-weighted) table in [Kenneth French's daily archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip) from 2000 onward, divided by 100 (absolute tolerance 1e-16). The October 2026 CRSP vintage ZIP had SHA-256 40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353. The upstream archive rolls forward. See [portfolio construction and attribution](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html).

Both tables are complete. The benchmark groups SIPP inc / 1000 by marr and e401. It stacks each FF49 industry once and splits dates at 2020-01-01. No observations are replicated. Upstream data retain their original terms.
