# yen_OA — watermarking research framework

CPU-only experimental repository for one IWT–Schur–SVD proposal with Givens authentication, HMAC-SHA256 (128-bit tag), BCH coding (255 carriers), and rotation synchronization. The official parameters and four literature-derived baselines remain unchanged. The proposal needs auxiliary metadata; it is not blind. See `REFERENCES.md` and `ORIGINAL_PROTOCOL.md` for the original method and baseline reproduction limitations. The original document describes the previous file layout and seed policy, not the new CLI.

## Quick start (Linux / WSL)

```bash
bash setup.sh
source .venv/bin/activate
python main.py --validate
python main.py --list
python main.py --profile smoke --workers 2
```

The dataset is already extracted; there is no download or secondary ZIP extraction step. The supplied images are 512×512 RGB; watermarks are resized to 64, 128 or 256 pixels. Python 3.10–3.12 recommended. Pillow needs JPEG2000 and WebP support. The supplied validation checks those codecs and the mathematical pipeline. GPU is not used.

## Run profiles

```bash
python main.py --profile pilot --workers 4
python main.py --profile full --workers 4
python main.py --profile extended --workers 4
python main.py --profile extended --experiment E10,E11,E13
python main.py --profile full --dry-run
```

`smoke` uses two test hosts, one calibration host, one watermark, size 64, five main conditions and reduced diagnostic grids, with uncalibrated baseline defaults. `pilot` uses all hosts and watermarks at size 64; `full` runs the original nine scientific experiments at all three sizes; `extended` runs all 20. Pilot/full/extended use calibration hosts only to select baseline parameters. Calibration is required only for E01/E02/E05 or their dependents. Smoke is not a publishable benchmark.

`--experiment` overrides the profile's experiment selection; dependencies are added automatically. `--out results/my_run` sets the output location; `--sizes 64,128` overrides sizes. A matching output directory resumes automatically (`--resume` is accepted but unnecessary). Changed dataset/profile/sizes/default parameters require a fresh output folder. `--no-plots` skips plots; `--no-zip` skips automatic results archive. `--plot-only` and `--export-only` work on existing output directories. A completed experiment is skipped even if it recorded failures; inspect its CSV and use a new output directory to retry. Primary benchmark and diagnostics resume per case; hyperparameter/math/Pareto evaluations cache successful subevaluations; calibration resumes by completed size. Security and controlled ECC restart their current experiment if interrupted. Supplementary stages run sequentially; `--workers` parallelizes the two primary benchmarks only. There is no hard runtime cutoff. Full and extended runs may take substantial CPU time.

Shell shortcuts: `bash run_smoke.sh`, `WORKERS=4 bash run_all.sh`, `PROFILE=extended WORKERS=4 bash run_all.sh`.

## Data and architecture

```
data/host/        13 test hosts (including Lenna)
data/host_train/   9 calibration hosts
data/watermark/    2 original watermark files
methods/          transforms, geometry, BCH, authentication, proposal, baselines
framework/        dataset, attacks, metrics, benchmark, registry, storage, reporting
experiments/      original supplementary experiments and new diagnostics
configs/          smoke, pilot, full and extended profiles
tests/            original numerical/integration validation
main.py           experiment scheduler and CLI
cli.py            standalone embed/extract with user-supplied key
```

`data_manifest.json` records per-file SHA-256 hashes. All 24 image files were compared byte-for-byte with the nested archive. No generated images substitute for original data. No validation split was introduced.

## Experiment registry

| ID | Experiment | Scope |
|---|---|---|
| E01 | Main comparison | Proposal + four baselines, 60 attacks + clean |
| E02 | Ablation | Proposal reference + 11 ablations, same protocol |
| E03 | Capacity | Derives payload and array metadata statistics from E06 |
| E04 | Sensitivity | One-factor grid on calibration hosts |
| E05 | Pareto | Calibration-selected operating points, test results |
| E06 | Mathematical | Algebraic residuals and authentication diagnostics |
| E07 | Security | Genuine/negative trials and binomial intervals |
| E08 | Complexity | Embed/extract time summaries from E01 |
| E09 | Statistics | Host bootstrap and paired Wilcoxon/Holm from E01 |
| E10 | Synchronization | Rotation angle and search step, no-sync reference in full |
| E11 | ECC | Controlled errors, empirical exact BCH recovery |
| E12 | Carrier selection | Pool fraction and margin parameter; eligibility/pool/distortion diagnostics |
| E13 | Combined attacks | 12 sequential stress configurations (one overlaps original protocol) |
| E14 | Image characteristics | Host entropy, gradient and variance vs E01 robustness |
| E15 | Local distortion | Spatial 16×16 block MSE, selected vs unselected |
| E16 | Authentication margin | Per-carrier post-rounding margin and pre-rounding summary |
| E17 | Metadata overhead | Actual compressed NPZ size and nominal payload ratio |
| E18 | Key sensitivity | Reuses E07 wrong-key trials |
| E19 | Failure analysis | Acceptance, selected decode failure/tag mismatch, eligibility |
| E20 | Visual comparison | Proposal examples, original/embedded/attacked/recovered PNGs; up to 3 hosts, 1 watermark, 1 size |

E02 includes its own proposal reference, so combined E01 + E02 has 17 method evaluations per host/watermark/size/condition (80,886 rows at full scale), including duplicate proposal measurements. The unique 16 configurations correspond to 76,128 rows. No new official proposal variants or baselines were introduced. E12 does not implement random or energy-based carrier selection; gap/radius effects remain in E02. E11 is a code-level test, not a matched-carrier image-level coding comparison. E08 measures elapsed time, not peak memory. E16 uses unaligned post-rounding scores; E19 cannot identify every possible cause of a rejection. These diagnostics are not cryptographic proofs.

## Reproducibility and outputs

The original standard attack registry is preserved. A stable case-specific SHA-256 seed derived from host, watermark, size and attack is now used across all competing methods, replacing a single repeated noise seed in the previous implementation. This changes noise realizations and may change numerical results; rerun comparisons rather than mix old and new outputs. The official algorithm equations and default parameters remain unchanged. Calibration and test data remain separate. Undefined authentication metrics are missing, not zero. `authorized_nc` is recorded only on accepted authentication in the benchmark. Diagnostic recovered images can be written for rejected trials and are not authenticated output.

Every run creates `protocol.json`, `environment.json`, `locked_config.json`, `execution_summary.csv`, per-experiment raw/summary CSVs and completion/checkpoint files. Main case failures are explicitly recorded; a failed case is not included in the successful aggregate. Inspect coverage and failures before reporting. Basic PDF/PNG plots and booktabs LaTeX summary tables are created when numeric columns support them; these are automatic diagnostic plots, not hand-curated manuscript figures. Results are archived as `<output>_results.zip`. No fabricated or precomputed research results are shipped.

## Standalone watermarking

```bash
export WATERMARK_KEY_HEX=$(python -c 'import secrets;print(secrets.token_hex(32))')
python cli.py embed --image data/host/athens.bmp --watermark data/watermark/wm.png --metadata meta.npz --output watermarked.png --size 64
python cli.py extract --image watermarked.png --metadata meta.npz --output recovered.png
```

Retain the same secret key and metadata for extraction. The benchmark's fixed public key is for reproducibility only.
