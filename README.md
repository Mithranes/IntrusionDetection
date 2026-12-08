# Network Intrusion Detection (CICIDS2017)

End-to-end ML pipeline that classifies network flows into 13 traffic classes
(benign plus attack types). Includes experiment tracking with MLflow, a FastAPI
prediction service, and Docker packaging.

## Results

Held-out test set (334,550 flows), stratified random split 70/15/15, evaluated once
after all modelling decisions were made on the validation set.

| Metric | Value |
|---|---|
| Macro-F1 (13 classes) | 0.959 |
| Accuracy | 0.9988 |
| BENIGN recall | 0.9995 |
| Binary attack precision / recall | 0.9972 / 0.9953 |

Accuracy is inflated because BENIGN is about 85% of the data, so macro-F1 is the
headline metric. The binary score is higher than the 13-class score because mixing
up two attack types no longer counts as an error.

| Class | Precision | Recall | F1 | Test support |
|---|---|---|---|---|
| BENIGN | 0.999 | 1.000 | 0.999 | 284,104 |
| DDoS | 1.000 | 0.999 | 1.000 | 19,199 |
| DoS Hulk | 0.998 | 0.996 | 0.997 | 25,903 |
| DoS GoldenEye | 0.995 | 0.994 | 0.995 | 1,542 |
| DoS slowloris | 0.993 | 0.993 | 0.993 | 808 |
| DoS Slowhttptest | 0.948 | 0.977 | 0.962 | 784 |
| FTP-Patator | 0.999 | 0.991 | 0.995 | 889 |
| SSH-Patator | 1.000 | 0.981 | 0.991 | 483 |
| Web Attack | 0.990 | 0.963 | 0.976 | 322 |
| PortScan | 0.935 | 0.939 | 0.937 | 293 |
| Bot | 0.777 | 0.694 | 0.734 | 216 |
| Infiltration | 1.000 | 0.800 | 0.889 | 5 |
| Heartbleed | 1.000 | 1.000 | 1.000 | 2 |

Bot is the weakest class: its flows overlap with benign traffic. Infiltration (5 rows)
and Heartbleed (2 rows) are too small for their scores to mean anything.
See Limitations before reading these numbers as real-world performance.

## Architecture

```
CSVs -> preprocessing.py -> train.py -> models/rf_cicids2017.joblib -> FastAPI -> Docker
                               |
                            MLflow (params, metrics, model per run)
```

## Project structure

```
src/preprocessing.py   cleaning for training and for inference
src/train.py           split, train, evaluate, log to MLflow, save model
api/main.py            /health and /predict endpoints
tests/                 tests for the inference preprocessing
Dockerfile             API image (model is mounted, not baked in)
```

## Quickstart

Download CICIDS2017 (MachineLearningCVE CSVs) into `data/raw/`.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt mlflow pytest matplotlib

python -m pytest -q
python -m src.train              # logs to ./mlruns, saves models/rf_cicids2017.joblib
mlflow ui                        # compare runs at http://localhost:5000
```

Serve the model:

```bash
docker build -t cicids-api .
docker run -p 8000:8000 -v "$(pwd)/models:/app/models:ro" cicids-api
```

On Windows Git Bash, prefix the run command with `MSYS_NO_PATHCONV=1`.
Then open http://localhost:8000/docs.

Example request body: a JSON object with a `flows` list, each flow a dictionary of
all 68 feature names to values. `null` is allowed for undefined values.

## Key design decisions

- **Shared preprocessing module.** Training and serving use the same code, to avoid
  train/serve skew. Training drops invalid rows; serving can't, so it replaces
  inf/NaN with 0 and flags the row with `undefined_inputs`.
- **Leakage-aware cleaning.** Duplicates are removed before the split (three passes,
  since removing `Destination Port` and merging labels creates new duplicates).
- **Destination Port removed.** It is a lab-setup shortcut: attacker and victim are
  fixed, so the port nearly identifies the class.
- **Web attack types merged** into one class. XSS and Brute Force have almost
  identical flow statistics and SQL Injection has too few rows to evaluate.
  This raised macro-F1 (about 0.855 to 0.948 on validation), so it reflects the
  merge, not a better model.
- **Validation for decisions, test used once** for the final numbers.
- **Pinned dependencies.** The model is a pickle, so training and serving must use
  the same scikit-learn version.
- **Model mounted into the container**, not baked in, so the image stays small and
  models can be swapped without rebuilding.
- **Class weights** Balanced class weights were tested; they raised rare-class
  recall but lowered macro-F1 and added false alarms on benign traffic, so the 
  unweighted model was kept. 

## Limitations

- **The random split is optimistic.** Flows come in long bursts from the same
  attack session, so near-identical flows land in both train and test. A
  day-based or group-based split was not tested, so the size of the effect is unknown.
- Heartbleed and Infiltration have only a handful of rows per split, so their
  scores are not meaningful.
- PortScan lost most of its rows to deduplication, so its score rests on few samples.
- Single lab dataset with a fixed attacker/victim setup. Other features may still
  identify that setup.
- CICIDS2017 has documented flow-builder errors and some mislabelled flows
  (Engelen et al., 2021).
- Class balance was changed by deduplication, so test proportions do not match
  real traffic.

## Possible next steps

- Day-based split for a more honest evaluation
- Model registry and loading the model from it
- Request logging and drift monitoring