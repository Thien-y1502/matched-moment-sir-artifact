# Reproduce C003

## Local preflight

```powershell
cd <LOCAL_WORKSPACE_REDACTED>
py -3.15 -m unittest discover -s tests -v
py -3.15 remote\run_c003_colab.py --mode smoke --output local_smoke --zip local_smoke_results.zip
```

## Official Colab CLI confirmation

```powershell
$src='remote\run_c003_colab.py'
$hash=(Get-FileHash -Algorithm SHA256 -LiteralPath $src).Hash.ToLowerInvariant()
& '<LOCAL_USER_PATH_REDACTED>' run --keep --session listq1-c003-confirm-20261028 --timeout 1200 $src --mode moderate --output /content/c003_results --zip /content/C003_colab_results.zip --source-sha256 $hash
```

Download `/content/C003_colab_results.zip`, export the session log, verify ZIP CRC and every internal SHA-256 entry, then stop only the named task session.
