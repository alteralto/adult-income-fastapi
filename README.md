# Adult Income Classifier

An educational MIPT machine-learning project: a binary classifier served through FastAPI, with a browser UI, Pydantic validation, and a documented JSON API.

## Model and data

The model is logistic regression with median imputation and scaling for numeric inputs, plus most-frequent imputation and one-hot encoding for categorical inputs. It uses nine of the original census attributes to predict whether income is `<=50K` or `>50K`.

The project uses the **Adult** dataset from the UCI Machine Learning Repository. It is licensed under CC BY 4.0; attribution: Barry Becker and Ronny Kohavi, DOI [10.24432/C5XW20](https://doi.org/10.24432/C5XW20). The dataset was also used in the MIPT course comprehensive assignment on classification and PCA.

Holdout metrics (25%, stratified, `random_state=42`): **accuracy 0.8003**, **F1 0.6654** for the minority `>50K` class (12,211 rows). They are stored alongside the trained model and reproduced by `python train.py`. The balanced class weights intentionally trade some overall accuracy for better minority-class recall.

## Run locally

```bash
python -m venv .venv
.venv/Scripts/activate
pip install -r requirements-dev.txt
python train.py
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000`; API docs are at `/docs`.

## Test and Docker

```bash
pytest -q
docker build -t adult-income-ml .
docker run --rm -p 8000:8000 adult-income-ml
```

The dataset reflects historical US census data and contains demographic biases. This educational demo must not be used for hiring, lending, compensation, or other consequential decisions.
