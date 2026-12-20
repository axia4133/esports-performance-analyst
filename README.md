# RiftInsight — AI Esports Performance Analyst

An independent, AI-assisted portfolio prototype that turns historical esports match snapshots into evidence-based review. Explore win/loss comparisons, minute-15 win probability, and coaching guidance in a dashboard or via Model Context Protocol (MCP).

**Important:** the default 2,400 matches are synthetic and reproducible, not actual Riot match records. The model's performance measures the simulated task only. No live Riot API, real-world validation, paid LLM call, fine-tuning, or cloud deployment is claimed.

## Quick start
Python 3.12 recommended. No API key is needed.
```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m riftinsight.evaluate
uvicorn riftinsight.app:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000. Choose a simulated player and try the analyst prompts. API docs: /docs.
```bash
python -m riftinsight.cli --player Aster --ask "Compare wins and losses"
```

## Architecture
```mermaid
flowchart LR
    CSV[CSV or seeded simulator] --> DB[(SQLite)]
    DB --> ML[Time-split logistic model]
    DB --> Tools[Read-only analytical tools]
    ML --> Tools
    KB[Eight coaching notes] --> Retrieval[TF-IDF or optional dense embeddings]
    Retrieval --> Tools
    Tools --> Local[Local router]
    Tools --> LLM[Optional OpenAI tool calling]
    Tools --> MCP[MCP stdio server]
    Local --> API[FastAPI]
    LLM --> API
    API --> UI[Browser dashboard]
```

## Verified local results
Reproduce with `python -m riftinsight.evaluate`; tracked output at [docs/evaluation.json](docs/evaluation.json).
60/20/20 split by distinct dates: 1,440 train, 480 validation, 480 test. Standardization fitted on training only; C selected on validation log loss (0.1). The baseline uses the training win rate (0.5097).

| Metric (480 synthetic holdout matches) | Logistic regression | Constant baseline |
|---|---:|---:|
| ROC-AUC ↑ | 0.8377 | 0.5000 |
| Brier score ↓ | 0.1664 | 0.2505 |
| Accuracy at .5 ↑ | 0.7458 | 0.4792 |
| Log loss ↓ | 0.4990 | 0.6941 |

Local agent regression evaluation: 10/10 expected analytical routes, 5/6 expected coaching citations in the two returned suggestions. The comeback question missed the target document. This is a small hand-authored regression set, not an independent generalization benchmark. The local implementation templates answers; it is not an LLM.

## Real-data import
Supply a legally obtained, anonymized CSV with the following columns:
```csv
match_id,player,played_on,role,gold_diff15,xp_diff15,cs_diff15,team_kill_diff15,objective_diff15,win
example-001,Player001,2025-01-01,MID,450,120,5,1,0,1
```
One observation per match ID, ISO date, role TOP/JUNGLE/MID/ADC/SUPPORT, signed numeric differences at minute 15, win 0 or 1. Snapshot predictors must not contain end-of-game information. For a valid split, provide at least 100 rows and 10 distinct dates with both classes in each time split. The app does not attest to your CSV provenance or measure feature availability.
```bash
python -m riftinsight.cli --db artifacts/imported.sqlite --csv /path/to/your.csv
RIFT_DB=artifacts/imported.sqlite uvicorn riftinsight.app:app
```
CSV import replaces the target database's contents after validation; use a separate path to preserve the demo. Input identifiers are parameterized, not executable SQL.

## Optional LLM and dense RAG
Set OPENAI_API_KEY in your shell (never commit it); optionally set OPENAI_MODEL. Select LLM mode in the dashboard. On request, document embeddings and question embeddings are sent to OpenAI; the question and selected player analytics are sent as tool evidence. Do not use personal/private data without permission. The system allows only four tools, locks queries to the selected player, caps the loop, validates JSON via Pydantic and rejects unknown citation IDs. A known citation ID is not proof that every claim is true. A failed remote call returns an error rather than silently claiming local output was an LLM response. Dense embeddings are recomputed per request for the tiny corpus; cache them for production.

The LLM API path is tested with a mock transport, not a live service. An optional judge scores support/relevance/uncertainty:
```bash
python -m riftinsight.evaluate --llm-judge
```
This runs billable remote requests. It has not been executed here; judge grades require calibration against human judgments. JSON object mode ensures syntactic JSON, not strict semantic correctness.

## MCP
Run `python -m riftinsight.mcp_server` with an MCP client using stdio. Configure command as your environment's absolute Python path, args as `["-m","riftinsight.mcp_server"]` and cwd as repo root (or install on PYTHONPATH).
Tools: player_profile, compare_outcomes, predict_latest, retrieve_guidance. The MCP server exposes the same analytics as the UI and does not itself invoke an LLM. Local tool listing and a profile call were verified over MCP stdio.

## Container and CI
```bash
docker build -t riftinsight .
docker run --rm -p 127.0.0.1:8000:8000 riftinsight
```
Dockerfile and CI workflow are provided; no production deployment or Docker image build was executed in the development environment. CI runs the unittest and evaluation commands. No cloud resources provisioned. A cloud deployment should add authentication, rate limiting, secrets management, telemetry and persistent storage before exposure.

## Code guide
- `data.py`: simulation, CSV ingestion, schema, indexed SQL queries
- `model.py`: temporal splits, scaled logistic regression, held-out scores
- `knowledge.py`: retrieval corpus and sparse/dense cosine similarity
- `agent.py`: local routing, optional remote tool calling, validated answer envelope
- `app.py`: API endpoints and frontend hosting
- `mcp_server.py`: standalone MCP tool server
- `evaluate.py`: fixed route/retrieval cases and optional judge
- `tests/test_system.py`: automated regression tests
- `static/`: original responsive dashboard
- `docs/roadmap.md`: experiment and production roadmap

Not affiliated with Riot Games. All demo player names are fictional.
