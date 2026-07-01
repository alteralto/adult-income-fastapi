from fastapi.testclient import TestClient

from app import app


client = TestClient(app)


def test_health() -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_prediction_and_validation() -> None:
    payload = {
        "age": 45, "workclass": "Private", "education": "Bachelors",
        "marital_status": "Married-civ-spouse", "occupation": "Exec-managerial",
        "relationship": "Husband", "hours_per_week": 45,
        "capital_gain": 0, "capital_loss": 0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["prediction"] in {"<=50K", ">50K"}
    assert abs(sum(response.json()["probabilities"].values()) - 1) < 0.01

    payload["age"] = 8
    assert client.post("/predict", json=payload).status_code == 422

