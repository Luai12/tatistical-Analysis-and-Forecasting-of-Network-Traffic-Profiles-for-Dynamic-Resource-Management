# Statistical Analysis and Forecasting of Network Traffic Profiles for Dynamic Resource Management in Multi-Orbital Satellite Access

Research codebase for a thesis on traffic profiling, forecasting, and queueing analysis of LEO/MEO satellite access using the Leontyeva retrial-queue CTMC model.

## Dataset

Real mobile traffic dataset from a Portuguese operator (provided by Prof. Luis M. Correia, IST/INESC-ID).

| Property | Value |
|----------|-------|
| Raw records | 44,009,843 |
| Cleaned records | 36,862,187 |
| Unique subscribers | 94,871 |
| Application classes | 16 |
| Time period | 2018-02-10 to 2018-03-04 (23 days) |
| Granularity | 1 hour |
| Columns | `START_HOUR`, `MASKED_MSISDN`, `APP_CLASS`, `UPLOAD`, `DOWNLOAD` |

## 3GPP Slice Mapping

Traffic is classified into three 5G/6G network slices:

| Slice | Applications | Records |
|-------|-------------|---------|
| **eMBB** (Enhanced Mobile Broadband) | Web Applications, Streaming, File Transfer, Music Streaming, Mail, P2P | ~14.9M |
| **URLLC** (Ultra-Reliable Low Latency) | Instant Messaging, Games, VoIP, DB Transactions | ~12.8M |
| **mMTC** (Massive IoT) | Others, Security, Terminals, Network Operation, File Systems, Legacy Protocols | ~9.2M |

## Pipeline Stages

### Stage A — Traffic Data Analysis

Chunked two-pass processing of the raw CSV (~3.6 GB) without loading it entirely into RAM:

1. **Pass 1:** Collect all `total_mb` values via memmap for Tukey IQR outlier bounds (factor = 3.0)
2. **Pass 2:** Filter, add `slice_id`, write cleaned Parquet + partial aggregates
3. **Post-processing:** Hourly/slice aggregation, user profiling (Heavy/Medium/Light), synthetic spatial placement (500x500 km grid), demand matrices, statistical profiling

**Key outputs:**
- `data/processed/cleaned_traffic.parquet` — cleaned dataset
- `outputs/tables/artifact1_slice_aggregated.csv` — hourly traffic by slice
- `outputs/tables/daily_profile.csv` — average daily pattern per slice
- `outputs/tables/burstiness_papr.csv` — Peak-to-Average Power Ratio per slice
- `outputs/tables/slice_correlation_matrix.csv` — inter-slice correlation
- `outputs/tables/demand_matrix_long.csv` — spatial demand matrix
- `outputs/figures/` — time series, heatmaps, histograms, correlation plots

### Forecasting

Per-slice hourly time series forecasting:

- **SARIMAX** with seasonal period = 24h (baseline)
- **LSTM** (PyTorch) or **MLP** (sklearn fallback) with MinMax scaling and sliding window

Metrics: RMSE, MAE, spike-weighted RMSE/MAE.

**Key outputs:**
- `outputs/tables/forecast_model_comparison.csv`
- `outputs/figures/forecast_vs_actual_{slice}.png`

### Stage B — Leontyeva LEO/MEO CTMC

Retrial queueing system per Leontyeva (ШТМО 2026). State space `(n, m)` where `n` = active sessions (0..N), `m` = requests in retrial orbit (0..M).

**Generator matrix Q transitions:**

```
Q[(n,m), (n+1,m)] = λ           n < N        (arrival served)
Q[(n,m), (n,m+1)] = λ           n = N, m < M (arrival → orbit)
Q[(n,m), (n-1,m)] = μ(n)        n > 0        (service completion)
Q[(n,m), (n+1,m-1)] = m·γ       n < N, m > 0 (retrial from orbit)
```

Service rate: `μ(n) = min(n, C_LEO)·μ_LEO + max(0, n − C_LEO)·μ_MEO`

**Stationary distribution:** `πQ = 0`, `Σπ = 1`

**QoS metrics (per Leontyeva paper):**

| Metric | Description |
|--------|-------------|
| `P_loss = π(N, M)` | Loss probability (all channels AND orbit full) |
| `P(n=N)` | Probability all channels busy |
| `E[n]`, `E[m]` | Expected active sessions / orbit queue length |
| `util_LEO`, `util_MEO` | Channel utilization per orbital level |

### Integration

Maps empirical traffic to CTMC arrival rate:

```
λ_t = α · total_mb_t / 3600
```

Two scenarios per run: **mean-load** (`λ = mean(λ_t)`) and **peak-load** (`λ = max(λ_t)`).

Calibration grid search over `α, N, M, C_LEO, μ_LEO, μ_MEO, γ` to find parameter combinations yielding interpretable blocking and utilization levels.

## Cursor agent skills

This repo includes a project-scoped Cursor skill:

| Skill | Location | Purpose |
|-------|-----------|---------|
| **humanizer** | `.cursor/skills/humanizer/SKILL.md` | Edit prose to strip common AI-writing patterns and keep tone natural (based on Wikipedia’s “Signs of AI writing” guidance). Invoke when revising thesis text, reports, or abstracts. |

To use it in Cursor, mention the skill by name (for example “use the humanizer skill on this paragraph”) or open the skill file and follow its workflow.

## Humanization pass (May 2026)

A thesis humanization pass was completed for the AI-flagged text segments in the source manuscript.

- Source document: `отчет/ВКР-2026_ТВиК_Дабван Л.М._НФИмд-01-24 .docx`
- Output document: `отчет/ВКР-2026_ТВиК_Дабван Л.М._НФИмд-01-24 _humanized.docx`
- Extracted flagged metadata: `отчет/_flagged.json`
- Rewrite stats: `отчет/_humanize_stats.json`

Verification summary:
- Paragraphs: `858 -> 858`
- Tables: `24 -> 24`
- Inline images: `26 -> 26`
- Red-highlighted runs (`w:highlight=red`): `571 -> 0`

## Project Layout

```
project/
├── .cursor/skills/humanizer/    # Cursor: humanizer skill (AI-writing cleanup)
├── data/                        # Applications_data_sample.csv (~3.6 GB)
├── data/processed/              # cleaned Parquet, hourly aggregates, metrics JSON
├── docs/                        # thesis documents, Leontyeva paper
├── outputs/
│   ├── tables/                  # CSV tables (slices, stats, forecasts, demand)
│   ├── figures/                 # PNG plots
│   ├── reports/                 # text summaries, DOCX reports
│   ├── markov/                  # stationary distribution, metrics
│   └── integration/             # scenario metrics, calibration grid, plots
├── src/
│   ├── preprocessing/           # chunked cleaning, loaders, dataset path
│   ├── analysis/                # slice mapping, statistics, spatial, users
│   ├── forecasting/             # SARIMAX, LSTM/MLP, timeseries
│   ├── markov/                  # Leontyeva params, CTMC generator, stationary solver
│   ├── integration/             # lambda derivation, scenarios, calibration
│   ├── visualization/           # stage A and forecast figures
│   ├── metrics/                 # forecast accuracy helpers
│   └── reports/                 # DOCX content (Russian academic text)
├── tests/                       # pytest suite
├── run_stage_a.py               # Stage A entry point
├── run_forecasting.py           # Forecasting entry point
├── run_stage_b.py               # Leontyeva CTMC entry point
├── run_integration.py           # Integration entry point
├── run_pipeline.py              # Full pipeline (A → forecast → B → integration)
├── run_calibration.py           # Calibration grid search
├── build_final_report.py        # Academic DOCX report builder
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

Optional: install `torch>=2.0` for LSTM forecasting (falls back to sklearn MLP if missing).

## Running

```bash
python run_stage_a.py           # Stage A — traffic analysis (~5 min on 44M rows)
python run_forecasting.py       # Per-slice SARIMAX + LSTM/MLP forecasting
python run_stage_b.py           # Leontyeva CTMC with default parameters
python run_integration.py       # λ from data → mean/peak CTMC scenarios
python run_pipeline.py          # All stages sequentially + DOCX report
python run_calibration.py       # Full α/capacity/service calibration grid
```

## Tests

```bash
pytest tests/
```

7 tests covering: package imports, slice mapping, Stage A pipeline, forecast metrics, integration scenarios, and Leontyeva CTMC verification (`|πQ| < 10⁻⁶`, `P_loss ≤ P(n=N)`).
