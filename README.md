# RiftInsight — AI Esports Performance Analyst

RiftInsight is an independent, locally runnable portfolio application that analyzes player histories, estimates their team's chance of winning from minute-15 team statistics, and retrieves coaching guidance. V2 supports actual professional match CSVs in Oracle's Elixir format; synthetic data remains available for a reproducible demo and automated tests.

## Quick start (real data)

Python 3.12 is recommended. No API key is required. Download the match-level CSV from [Oracle's Elixir](https://oracleselixir.com/tools/downloads) or use your existing copy. The source CSV and SQLite databases are **not distributed in this repository**; keep them locally and respect the data provider's and Riot's terms. The recorded V2 benchmark uses the user-supplied 2026 file, identified by SHA-256 in [docs/evaluation.json](docs/evaluation.json).

From a fresh clone (PowerShell, Windows):

```powershell
git clone https://github.com/axia4133/esports-performance-analyst.git
cd esports-performance-analyst
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m riftinsight.cli --csv "$HOME\Downloads\2026_LoL_esports_match_data_from_OraclesElixir.csv"
.venv\Scripts\python.exe -m riftinsight.evaluate
.venv\Scripts\python.exe -m uvicorn riftinsight.app:app --host 127.0.0.1 --port 8000
```

Adjust the CSV path to where you saved the file. Directly invoking the virtual environment's Python avoids PowerShell activation-policy issues. If you already cloned the repository, run `git pull --ff-only origin main` instead of cloning again. On macOS/Linux:

```bash
git clone https://github.com/axia4133/esports-performance-analyst.git
cd esports-performance-analyst
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m riftinsight.cli --csv "$HOME/Downloads/2026_LoL_esports_match_data_from_OraclesElixir.csv"
python -m riftinsight.evaluate
python -m uvicorn riftinsight.app:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**. Search for a professional player, select the profile, and try the four preset prompts. API docs: http://127.0.0.1:8000/docs. Stop the server with Ctrl+C. On future runs, start the server again; re-import only if the data changes.

The default V2 database is `artifacts/riftinsight.sqlite`. Import replaces its data only after the file passes dataset-level validation. A V1 database at `artifacts/matches.sqlite` is untouched; the old 10-column simplified CSV and schema are not compatible with the V2 importer. If no V2 database exists and you skip import, the app initializes a clearly labeled synthetic demo. You can keep separate databases:

```bash
python -m riftinsight.cli --db artifacts/demo.sqlite
RIFT_DB=artifacts/demo.sqlite python -m uvicorn riftinsight.app:app
```

On PowerShell use `$env:RIFT_DB="artifacts/demo.sqlite"` before starting the server, and remove it with `Remove-Item Env:RIFT_DB` before using the default real database.

## Architecture and analytical grain

```mermaid
flowchart LR
    CSV[Oracle's Elixir CSV or synthetic fixtures] --> Ingest[Validate and group games]
    Ingest --> DB[(SQLite games + participants)]
    DB --> ML[Blue-side logistic regression]
    DB --> Tools[Read-only analytical tools]
    ML --> Tools
    KB[Authored coaching notes] --> Retrieval[TF-IDF or optional dense embeddings]
    Retrieval --> Tools
    Tools --> Agent[Local router / optional LLM]
    Agent --> API[FastAPI]
    API --> UI[Browser dashboard]
    Tools --> MCP[MCP stdio server]
```

- **games**: one row per unique league + game ID. Stores calendar date and time, team names, four Blue-minus-Red minute-15 features, and Blue-side outcome.
- **participants**: one row per (match ID, participant ID); stable player ID has a unique constraint within the game and a foreign key links the game. Stores individual opponent-relative gold, XP and CS differentials, role and side.
- **matches**: SQL view joins the two tables and expresses team features and outcome relative to the selected player's side.
- **metadata**: dataset provenance, schema version and import audit.

A single game has up to ten identifiable player rows, but the outcome is shared by teammates. Training on repeated player outcomes would inflate the effective sample size and can create leakage if matches cross splits. Instead, the model learns from **one Blue-side observation per game**. At prediction time a Red player's team-relative inputs are negated to recover the Blue perspective; its probability is one minus the Blue probability. Teammates therefore receive the same estimate. The individual statistics remain available for descriptive player analysis and coaching.

## Ingestion and feature provenance

Required columns include game ID, league, timestamp, completeness, participant ID, side, position, stable player ID/name, team, result, minute-15 gold/XP/CS differentials and kills. The importer groups league/game IDs, checks twelve distinct rows and two team summaries, checks roles, sides, dates, outcomes and numeric bounds, and drops complete game groups with unavailable/invalid minute-15 team telemetry. It counts missing identities separately: a game with a valid team snapshot can train the model even if some individual profiles cannot be identified. It does not invent identities or impute absent statistics. CSV header/structural errors and invalid overall training data reject the import; excluded observations are reported, not silently lost.

Model inputs (team-level, at minute 15):
- Gold differential
- XP differential
- CS differential
- Kill differential = Blue team kills at 15 − Red team kills at 15 (not kills minus deaths; executions can make deaths differ)

The uploaded 2026 CSV does not contain objective counts timestamped at minute 15. End-of-game objectives, gold, kills, game length and later snapshots are excluded. The final result is the supervised label only. Individual player metrics are not model features. Source: [Oracle's Elixir data dictionary](https://lol.timsevenhuysen.com/matchdata/match-data-dictionary/) and the supplied CSV header.

## Verified V2 historical evaluation

The local evaluation on the supplied file is recorded in [docs/evaluation.json](docs/evaluation.json). The input contains 120,024 rows and 10,002 games. The importer retains 9,796 games across 309 calendar dates (2026-01-08 to 2026-12-20), excludes 193 incomplete games and 13 with invalid/missing minute-15 team features, and skips 1,930 participant rows without stable identity. There are 96,030 eligible identifiable player observations and 2,456 unique player IDs.

Split by distinct game dates (60/20/20; uneven dates mean unequal row percentages):
- Training: 6,277 games before 2026-07-21.
- Validation: 2,564 games from 2026-07-21 through 2026-09-20.
- Test: 955 games from 2026-09-21 onward.

StandardScaler and logistic regression fit on training only; validation log loss selects C from 0.01, 0.1, 1, 10. The winning C is 10 (very close to 1); no refit on validation or test. The baseline predicts the training Blue-side win rate (0.5327) for every held-out game.

| Metric (955 historical games) | Constant baseline | Logistic regression |
|---|---:|---:|
| ROC-AUC ↑ | 0.5000 | 0.8378 |
| Accuracy at .5 ↑ | 0.5393 | 0.7466 |
| Log loss ↓ | 0.6901 | 0.4902 |
| Brier score ↓ | 0.2485 | 0.1638 |

The recorded synthetic metrics are separate: [docs/evaluation-synthetic.json](docs/evaluation-synthetic.json). Do not confuse demo metrics with the historical benchmark.

The historical evaluation has limitations: a single season and chronological split, excluded telemetry (uneven by league), professional matches only, and no prospective validation or independent verification of the source CSV. It measures match outcome ranking and probability error, not causal effects of coaching or a player's individual contribution. Predictions are retrospective; this is not a live Riot API or production deployment. For the latest match of an infrequently recorded player, the date can be in the training/validation period; only the stated held-out aggregate is independent test performance.

## Assistant, evaluation and interfaces

The local analyst uses keyword routing, fixed answer templates, and TF-IDF cosine retrieval over eight authored coaching passages. The optional LLM can invoke four allowlisted read-only tools and use evidence IDs; it does not calculate the model probability itself. Coaching passages are general review suggestions, not verified explanations of particular matches. The fixed regression evaluation measures expected routing and retrieval. The recorded run achieved 10/10 routes and 5/6 expected coaching citations; the comeback query missed its target. This small set is not an independent benchmark of assistant quality.

Use the CLI to query the same engine:

```bash
python -m riftinsight.cli --player Faker --ask "Compare wins and losses"
python -m riftinsight.evaluate
```

Player names are resolved to stable IDs when unique; use the exact player ID for ambiguous names. The UI searches by player or team. MCP server: `python -m riftinsight.mcp_server` with a compatible MCP client using stdio. Tools: player_profile, compare_outcomes, predict_latest, retrieve_guidance. The MCP server itself does not use an LLM.

## Optional LLM and dense retrieval

Set OPENAI_API_KEY in your shell (never commit it); optionally set OPENAI_MODEL. Select LLM mode in the dashboard. Document and question embeddings are sent to OpenAI, and questions and selected-player tool evidence may be sent for response generation; use only data you are permitted to share. The model can invoke only four tools, cannot change the selected player, and the app checks response structure and citation IDs. A citation ID is not proof of factual correctness. Remote failures are reported rather than masquerading as local answers. API path is covered by a mock test, not a verified paid live request. Optional judge: `python -m riftinsight.evaluate --llm-judge` (billable; not run here). Judge scores need human calibration.

## Tests, deployment and code guide

Run `python -m unittest discover -s tests -v`. Tests use synthetic and invented Oracle-format fixtures and cover reproducibility, database cleanup, ingestion/audit, match-level train/test isolation, team-perspective symmetry, SQL, API, MCP wrappers and mocked LLM calls. The full 2026 file is not necessary for CI. Dockerfile and CI are provided; no production deployment is claimed. For real-data Docker usage, import locally then bind-mount the database with appropriate read/write permissions and set RIFT_DB. See [docs/roadmap.md](docs/roadmap.md).

- `data.py`: ingestion, schema, audit and SQL
- `model.py`: chronological splitting, standardization, training, scoring, team probability
- `knowledge.py`: coaching corpus and retrieval
- `agent.py`: routing, LLM integration and evidence safeguards
- `app.py`: API endpoints and static frontend hosting
- `cli.py`, `mcp_server.py`: terminal and MCP interfaces
- `evaluate.py`, `tests/test_system.py`: evaluation and automated tests
- `static/`: dashboard

Not affiliated with Riot Games or Oracle's Elixir.
