# AeroPredict AI

Aircraft Grounding & Maintenance Delay Intelligence System — MVP.

## Features
- Grounding event register with SQLite persistence and CSV/XLSX import.
- Executive dashboard and historical performance charts.
- Multiple contributing delay factors per event and Pareto analysis.
- Rules-based rollout risk screening.
- Bottleneck identification and management action suggestions.
- CSV, Excel and PDF management exports.

## Important limitations
- `data/sample_grounding_data.csv` contains synthetic demonstration records only.
- Synthetic records are not used to train machine-learning models.
- The MVP's live prediction page uses transparent rules, not trained AI.
- The optional model-training routine requires at least 40 completed actual records and a valid chronological split. It is a baseline and requires independent validation before operational use.
- No guaranteed rollout date is produced.
- Fleet availability percentage is not calculated because fleet exposure/in-service denominator data is not captured.
- Delay-factor hours are user-attributed and may overlap. They must not automatically be treated as unique aircraft downtime.
- Streamlit Community Cloud local storage is not durable. Use a managed PostgreSQL service for persistent multi-user production use.

## Run locally (Windows)
1. Install Python 3.10 or 3.11.
2. Extract the project ZIP.
3. Open Command Prompt in the `AeroPredict_AI` folder.
4. Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Start the application:

```bash
streamlit run app.py
```

7. In the browser, open the local URL shown by Streamlit (normally `http://localhost:8501`).

## Load demonstration data
1. Open **Grounding Records**.
2. Set **Imported data classification** to **Synthetic demonstration**.
3. Upload `data/sample_grounding_data.csv`.
4. Click **Import uploaded records**.

The application preserves this classification. Synthetic records are excluded from model training.

## GitHub deployment
1. Create a new empty GitHub repository.
2. Extract this project and upload the contents of `AeroPredict_AI` to the repository root.
3. Confirm `requirements.txt`, `app.py` and the `data/` folder are in the repository root.
4. In Streamlit Community Cloud, select **Create app**.
5. Select the repository, branch and `app.py` as the main file.
6. Deploy.

## Storage warning
The SQLite file `aeropredict.db` is local and is excluded from Git. Streamlit Community Cloud may discard local database changes after restart or redeployment. Do not use this MVP as a production system for airline records until persistent managed storage, authentication, authorisation, backups, audit trail and security review are implemented.

## Data import format
CSV/XLSX imports require at least:
- `reference`
- `registration`
- `start_datetime`

Other columns are optional and should use the field names in `database.py`. Dates should be ISO-like strings such as `2026-12-11 14:30:00`. Duplicate reference numbers are rejected.

## Suggested next development steps
1. Add dedicated sample-data loader preserving Synthetic classification.
2. Add user authentication, role-based access and immutable audit trail.
3. Move database access behind a repository interface and add PostgreSQL.
4. Add event-level contributing-factor editing and investigation evidence.
5. Build a validated time-stamped prediction dataset and model monitoring workflow.
6. Add PDF reporting and deployment health checks.
