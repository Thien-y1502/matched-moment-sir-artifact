#!/usr/bin/env python3
"""Download genuine public multi-region COVID-19 surveillance data with SHA-256 provenance.

Source:
  Italian Dipartimento della Protezione Civile (PCM-DPC) official regional surveillance repository:
  https://raw.githubusercontent.com/pcm-dpc/COVID-19/master/dati-regioni/dpc-covid19-ita-regioni.csv

This script verifies HTTP 200, writes the raw CSV verbatim, computes its SHA-256 digest,
and records verifiable provenance metadata in results/real_epidemic_provenance.json.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "results" / "data_raw"
PROV_PATH = ROOT / "results" / "real_epidemic_provenance.json"

DATA_URL = (
    "https://raw.githubusercontent.com/pcm-dpc/COVID-19/master/"
    "dati-regioni/dpc-covid19-ita-regioni.csv"
)
REPO_URL = "https://github.com/pcm-dpc/COVID-19"
LICENSE_DESC = "CC-BY-4.0 (Presidenza del Consiglio dei Ministri - Dipartimento della Protezione Civile)"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = DATA_DIR / "dpc-covid19-ita-regioni.csv"

    req = urllib.request.Request(
        DATA_URL,
        headers={"User-Agent": "matched-moment-sir-reproducibility/1.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = int(resp.status)
        if status != 200:
            raise RuntimeError(f"Expected HTTP 200 from {DATA_URL}, got {status}")
        payload = resp.read()
        etag = resp.headers.get("ETag")
        last_modified = resp.headers.get("Last-Modified")

    if len(payload) < 100000:
        raise RuntimeError(f"Downloaded payload unexpectedly small: {len(payload)} bytes")

    out_csv.write_bytes(payload)
    digest = sha256_bytes(payload)
    n_lines = payload.count(b"\n")

    provenance = {
        "dataset_name": "Italy PCM-DPC Regional COVID-19 Surveillance Time Series",
        "source_repository": REPO_URL,
        "download_url": DATA_URL,
        "license": LICENSE_DESC,
        "http_status": status,
        "downloaded_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "etag": etag,
        "last_modified": last_modified,
        "local_relative_path": "results/data_raw/dpc-covid19-ita-regioni.csv",
        "byte_length": len(payload),
        "line_count": n_lines,
        "sha256": digest,
        "population_reference": (
            "ISTAT resident population by region (1 January 2020 official census baseline, "
            "Italian National Institute of Statistics, https://demo.istat.it/)"
        ),
    }

    PROV_PATH.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"Downloaded {len(payload):,} bytes ({n_lines:,} lines) -> {out_csv}")
    print(f"SHA-256: {digest}")
    print(f"Provenance written -> {PROV_PATH}")


if __name__ == "__main__":
    main()
