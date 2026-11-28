# Vantara Customer Behavior Prediction Platform

End-to-end ML/DL platform for churn prediction, CLV estimation, segmentation, and explainability.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Place `online_retail_II.xlsx` in `data/raw/` (downloaded from UCI). Then:

```bash
python -m src.data.build_dataset
```

## Training

```bash
python -c "from src.models.train_classical import train_all; train_all()"
python -c "from src.models.train_clv import train_clv; train_clv()"
python -c "from src.models.train_dl import train_ann, train_lstm, train_autoencoder; train_ann(); train_lstm(); train_autoencoder()"
python -c "from src.segmentation.clustering import run_segmentation; run_segmentation()"
python -c "from src.explainability.shap_explain import explain_global, explain_individual; explain_global(); [explain_individual(i) for i in (0,1,2)]"
python -c "from src.explainability.lime_explain import lime_example; lime_example()"
```

## Run API

```bash
uvicorn api.main:app --reload
# docs at http://localhost:8000/docs
```

## Run Dashboard

```bash
streamlit run frontend/dashboard.py
```

## Tests

```bash
pytest tests/ -q
```

## Docker

```bash
docker-compose up
```