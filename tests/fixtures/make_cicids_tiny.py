"""Regenerate tests/fixtures/cicids_tiny/*.csv.

SYNTHETIC data shaped like CIC-IDS2017 -- real column names (including the
leading spaces the original CSVs ship with), a constant column, inf and NaN in
the rate columns, exact duplicate rows, and the latin-1 0x96 byte inside the
"Web Attack" labels. It exists so CI can exercise the IDS ingestion path without
the 1 GB dataset. It is NOT a sample of the real data and no metric computed on
it means anything.

    python tests/fixtures/make_cicids_tiny.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "cicids_tiny"

COLUMNS = [
    " Destination Port",
    " Flow Duration",
    " Total Fwd Packets",
    " Total Backward Packets",
    "Flow Bytes/s",
    " Flow Packets/s",
    " Fwd Packet Length Mean",
    " Bwd PSH Flags",  # constant 0 in the real data too
    " Label",
]

# label -> (port, duration scale, fwd pkts, bwd pkts, pkt len)
PROFILES = {
    "BENIGN": (443, 1e5, 10, 9, 300.0),
    "DDoS": (80, 1e3, 3, 0, 6.0),
    "PortScan": (22, 50.0, 1, 1, 0.0),
    "Web Attack \x96 Brute Force": (80, 5e6, 20, 18, 120.0),
}


def _rows(rng: np.random.Generator, label: str, n: int) -> pd.DataFrame:
    port, dur, fwd, bwd, plen = PROFILES[label]
    duration = rng.gamma(2.0, dur, n)
    f = rng.poisson(fwd, n) + 1
    b = rng.poisson(bwd, n)
    length = np.abs(rng.normal(plen, plen * 0.2 + 1, n))
    bytes_s = (f * length) / (duration / 1e6)
    pkts_s = (f + b) / (duration / 1e6)
    return pd.DataFrame(
        {
            COLUMNS[0]: np.full(n, port),
            COLUMNS[1]: duration.round(0),
            COLUMNS[2]: f,
            COLUMNS[3]: b,
            COLUMNS[4]: bytes_s,
            COLUMNS[5]: pkts_s,
            COLUMNS[6]: length.round(3),
            COLUMNS[7]: 0,
            COLUMNS[8]: label,
        }
    )


def build(seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    monday = pd.concat([_rows(rng, "BENIGN", 90), _rows(rng, "Web Attack \x96 Brute Force", 30)], ignore_index=True)
    friday = pd.concat(
        [_rows(rng, "BENIGN", 60), _rows(rng, "DDoS", 40), _rows(rng, "PortScan", 40)], ignore_index=True
    )
    # Dirt the real dataset has: zero-duration flows give inf/NaN rates...
    friday.loc[0:2, "Flow Bytes/s"] = np.inf
    friday.loc[3, " Flow Packets/s"] = -np.inf
    friday.loc[4, "Flow Bytes/s"] = np.nan
    # ...and exact duplicate rows.
    friday = pd.concat([friday, friday.iloc[10:15]], ignore_index=True)
    return monday, friday


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    monday, friday = build()
    # latin-1, like the originals: the 0x96 byte in "Web Attack" is not valid UTF-8.
    monday.to_csv(OUT / "Monday-WorkingHours.pcap_ISCX.csv", index=False, encoding="latin-1")
    friday.to_csv(OUT / "Friday-WorkingHours.pcap_ISCX.csv", index=False, encoding="latin-1")
    print(f"wrote {len(monday)} + {len(friday)} rows to {OUT}")


if __name__ == "__main__":
    main()
