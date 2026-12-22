# Bridge condition prediction

How much can a bridge’s age and traffic volume tell us about its recorded condition? This project compares five classifiers, serves a decision tree in Streamlit and tracks predictions against later feedback.

[Model metrics](metrics.json) · [Training code](src/train.py) · [Streamlit app](app/app.py) · [Monitoring](src/monitor.py)

## What the model learned

I removed 128 duplicate rows from 720 observations. All **101 bridges labelled good** in the cleaned dataset were older than 50 years and carried more than 2,000 vehicles. Within that group, 81 other bridges were labelled poor.

A rule using those two thresholds matched the tuned tree’s F1 score. The pattern is unusual and the thresholds came from exploring the full dataset. An independent dataset and verified label definitions would be essential before drawing conclusions about real structures.

## Results

The test split contains **119 bridges**, including 20 labelled good and 99 labelled poor. Precision, recall and F1 below refer to the good class.

| Model | Accuracy | Precision | Recall | F1 | Poor predicted as good |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.832 | 0.500 | 0.350 | 0.412 | 7 |
| Random forest | **0.891** | **0.667** | 0.700 | 0.683 | **7** |
| Tuned decision tree | 0.849 | 0.526 | **1.000** | **0.690** | 18 |

The final tree found all 20 good bridges. It also labelled 18 poor bridges as good, compared with seven for random forest. That trade-off matters more than the small F1 difference. This is an educational demonstration and should never guide a structural safety decision.

The [saved training run](models/model_info.json) reports a ROC AUC of 0.936 and a five-fold cross-validation F1 of 0.727 ± 0.040. Class weights affect the model score. The app shows the observed share of good labels in the training group to give it context.

## Run the application

The repository includes the model. Start with Python 3.12 and run these commands from a terminal.

```bash
git clone https://github.com/flame2498/bridge-prediction-system.git
cd bridge-prediction-system
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

Open [the app](http://localhost:8501). The model takes age in years and traffic volume. Training inputs ranged from 1 to 99 years and 51 to 4,966 vehicles. Use the **Monitoring** tab to review past predictions or add a confirmed label.

You can also try predictions and inspect logs from the command line.

```bash
python -m src.predict --age 80 --traffic 3500
python -m src.predict --age 30 --traffic 1000
python -m src.monitor
```

## Explore the work

| Step | Files and decisions |
| --- | --- |
| Prepare | [Data exploration](notebooks/sprint1.ipynb) and [preprocessing](src/preprocessing.py) cover duplicates, category spelling, the stratified split, traffic per year and the age–traffic rule. |
| Compare | [Model comparison](notebooks/sprint2.ipynb) covers logistic regression, decision tree, random forest, SVM and naive Bayes. [Tuning](notebooks/sprint3.ipynb) explores feature selection and hyperparameters. |
| Predict | [Prediction code](src/predict.py) validates inputs and logs predictions, model versions and feedback to `logs/predictions.csv`. The app loads `models/model.pkl` using scikit-learn 1.9.1. |
| Monitor | [Monitoring code](src/monitor.py) runs a two-sample Kolmogorov–Smirnov test after 30 predictions. After 20 confirmed outcomes, it flags a drop in F1 greater than 0.15 from the test baseline. |

## Reproduce and deploy

- For notebooks, DVC and MLflow, install `python -m pip install -r requirements-dev.txt`.
- Run `python -m src.train --no-save` to compare a training run with the saved model. Remove `--no-save` to replace the local model and metrics.
- Use `mlflow ui --backend-store-uri sqlite:///mlflow.db` to inspect runs. The [DVC pipeline](dvc.yaml) supports `dvc repro` and `dvc metrics show`.
- Run `docker compose up --build` to use [Docker Compose](docker-compose.yml) with persistent local logs. For Streamlit Community Cloud, select `app/app.py` as the entry point. Local logs on that service may reset when the app restarts.

---

[Charan Teja Siliveru](https://github.com/flame2498) · [Project portfolio](https://github.com/flame2498/flame2498#readme)
