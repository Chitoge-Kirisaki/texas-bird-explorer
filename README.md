# Texas Bird Explorer

Streamlit app exploring eBird bird sightings in Texas (January, May, and October 2024) joined with SimpleMaps ZIP code data, plus an AI Vis Agent page that answers questions with charts.

## Files

- `app.py`: Streamlit entry point and sidebar navigation
- `pages/q1.py` to `pages/q6.py`: one page per research question
- `pages/ask.py`: Vis Agent chat page
- `pages/species_filter.py`: shared species search used by every question page
- `vis_agent.py`: tool-calling Vis Agent (select_dataset, design_chart, test_chart, review_chart, save_chart)
- `data_commons.py`: loads the bird data and builds the agent's four datasets, with their descriptions

## Run locally

Needs Python 3.11+, a Google Cloud login with access to the `cs329e-fall2026rocketlabs` bucket, and a Gemini API key.

```
python -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
gcloud auth application-default login
$env:GOOGLE_API_KEY = "your-key"
venv\Scripts\python -m streamlit run app.py
```

Run the agent from the command line:

```
venv\Scripts\python vis_agent.py "Which birds are found in the most places in Texas?"
```

## Deploy

Deployed to Cloud Run service `bird-app` (project Team-Rocket, region us-central1) behind IAP. The API key comes from the Secret Manager secret `google-api-key`; never commit it.

```
gcloud run deploy bird-app --source . --region us-central1 --set-secrets "GOOGLE_API_KEY=google-api-key:latest" --memory 2Gi
```
