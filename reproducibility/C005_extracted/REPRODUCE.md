# Reproduce C005

```powershell
cd <LOCAL_WORKSPACE_REDACTED>
py -3.15 -m unittest discover -s tests -v
py -3.15 src\run_c005_colab.py --mode smoke --output development\local_smoke_rerun --zip development\local_smoke_rerun.zip
```

For official confirmation, compute the source hash and use the q1-research-os launcher with mode `moderate`, then verify ZIP CRC and all manifest hashes before stopping the named session.
