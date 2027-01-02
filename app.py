from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import spaces
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


SEED = 42
DATA_PATH = Path(__file__).resolve().parent / "data" / "food_orders_project.csv"
TRAFFIC_MAP = {"Low": 0, "Medium": 1, "High": 2, "Jam": 3}
NUMERIC_FEATURES = [
    "distance_km",
    "items_in_order",
    "order_value_inr",
    "prep_time_min",
    "promised_time_min",
    "is_weekend",
    "rider_rating",
    "rider_active_orders",
    "restaurant_rating",
    "traffic_score",
]
CATEGORICAL_FEATURES = ["city", "cuisine", "weather", "time_of_day"]


def load_and_train():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Project dataset not found: {DATA_PATH}")

    orders = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    for column in ("weather", "traffic", "city", "cuisine", "time_of_day"):
        orders[column] = orders[column].str.strip().str.title()

    orders = orders[
        orders["delivery_time_min"].between(1, 180)
    ].reset_index(drop=True)

    for column in ("rider_rating", "rider_active_orders", "restaurant_rating"):
        orders[column] = orders[column].fillna(orders[column].median())

    orders["traffic_score"] = orders["traffic"].map(TRAFFIC_MAP)
    if orders["traffic_score"].isna().any():
        raise ValueError("Dataset contains traffic categories not supported by the model.")

    features = pd.get_dummies(
        orders[NUMERIC_FEATURES + CATEGORICAL_FEATURES],
        drop_first=True,
        dtype=float,
    )
    eta_target = orders["delivery_time_min"]
    late_target = orders["late"]
    (
        x_train,
        x_test,
        eta_train,
        eta_test,
        late_train,
        late_test,
    ) = train_test_split(
        features,
        eta_target,
        late_target,
        test_size=0.3,
        random_state=SEED,
    )

    eta_model = DecisionTreeRegressor(max_depth=7, random_state=SEED)
    eta_model.fit(x_train, eta_train)
    eta_predictions = eta_model.predict(x_test)

    late_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=SEED),
    )
    late_model.fit(x_train, late_train)
    late_predictions = late_model.predict(x_test)

    errors = pd.DataFrame(
        {
            "actual_min": eta_test,
            "abs_error": np.abs(eta_predictions - eta_test),
        }
    )
    errors["band"] = pd.cut(
        errors["actual_min"],
        bins=[0, 30, 50, 1000],
        labels=["Under 30 min", "30 to 50 min", "Over 50 min"],
    )
    band_errors = (
        errors.groupby("band", observed=True)["abs_error"].mean().to_dict()
    )
    margins = {
        "Under 30 min": float(band_errors["Under 30 min"]),
        "30 to 50 min": float(band_errors["30 to 50 min"]),
        "Over 50 min": float(band_errors["Over 50 min"]),
    }

    metrics = {
        "eta_mae": mean_absolute_error(eta_test, eta_predictions),
        "eta_r2": r2_score(eta_test, eta_predictions),
        "late_accuracy": accuracy_score(late_test, late_predictions),
        "late_recall": recall_score(late_test, late_predictions),
        "late_f1": f1_score(late_test, late_predictions),
    }
    category_options = {
        column: sorted(orders[column].dropna().unique().tolist())
        for column in CATEGORICAL_FEATURES
    }
    category_options["traffic"] = sorted(orders["traffic"].dropna().unique().tolist())
    numeric_defaults = {
        "distance_km": float(orders["distance_km"].median()),
        "items_in_order": int(orders["items_in_order"].median()),
        "order_value_inr": int(orders["order_value_inr"].median()),
        "prep_time_min": int(orders["prep_time_min"].median()),
        "promised_time_min": int(orders["promised_time_min"].median()),
        "rider_rating": float(orders["rider_rating"].median()),
        "rider_active_orders": int(orders["rider_active_orders"].median()),
        "restaurant_rating": float(orders["restaurant_rating"].median()),
    }
    numeric_bounds = {
        "distance_km": (
            float(orders["distance_km"].min()),
            float(orders["distance_km"].max()),
        ),
        "items_in_order": (
            int(orders["items_in_order"].min()),
            int(orders["items_in_order"].max()),
        ),
        "order_value_inr": (
            int(orders["order_value_inr"].min()),
            int(orders["order_value_inr"].max()),
        ),
        "prep_time_min": (
            int(orders["prep_time_min"].min()),
            int(orders["prep_time_min"].max()),
        ),
        "promised_time_min": (
            int(orders["promised_time_min"].min()),
            int(orders["promised_time_min"].max()),
        ),
        "rider_rating": (1.0, 5.0),
        "rider_active_orders": (
            int(orders["rider_active_orders"].min()),
            int(orders["rider_active_orders"].max()),
        ),
        "restaurant_rating": (1.0, 5.0),
    }
    return (
        orders,
        features.columns,
        eta_model,
        late_model,
        margins,
        metrics,
        category_options,
        numeric_defaults,
        numeric_bounds,
    )


(
    orders,
    feature_columns,
    eta_model,
    late_model,
    error_margins,
    model_metrics,
    categories,
    defaults,
    bounds,
) = load_and_train()


@spaces.GPU(duration=10)
def predict_order(
    city,
    cuisine,
    weather,
    traffic,
    time_of_day,
    distance_km,
    items_in_order,
    order_value_inr,
    prep_time_min,
    promised_time_min,
    is_weekend,
    rider_rating,
    rider_active_orders,
    restaurant_rating,
):
    row = {
        "distance_km": distance_km,
        "items_in_order": items_in_order,
        "order_value_inr": order_value_inr,
        "prep_time_min": prep_time_min,
        "promised_time_min": promised_time_min,
        "is_weekend": int(is_weekend == "Weekend"),
        "rider_rating": rider_rating,
        "rider_active_orders": rider_active_orders,
        "restaurant_rating": restaurant_rating,
        "traffic_score": TRAFFIC_MAP[traffic],
    }
    row.update(
        {
            f"{column}_{value}": 1.0
            for column, value in {
                "city": city,
                "cuisine": cuisine,
                "weather": weather,
                "time_of_day": time_of_day,
            }.items()
        }
    )
    input_frame = pd.DataFrame([row]).reindex(
        columns=feature_columns, fill_value=0.0
    )

    eta = max(float(eta_model.predict(input_frame)[0]), 5.0)
    if eta < 30:
        margin = error_margins["Under 30 min"]
    elif eta < 50:
        margin = error_margins["30 to 50 min"]
    else:
        margin = error_margins["Over 50 min"]

    risk = int(late_model.predict(input_frame)[0])
    risk_score = float(late_model.predict_proba(input_frame)[0, 1])
    status = "⚠️ Late risk flagged" if risk else "✅ No late-risk flag"
    return (
        f"### ETA: {round(eta)} minutes\n"
        f"**Typical-error range:** {round(max(eta - margin, 5))}–{round(eta + margin)} min  \n"
        f"**Promised time:** {round(promised_time_min)} min  \n"
        f"**Late-risk model:** {status}  \n"
        f"**Late-risk score:** {risk_score:.1%} *(not calibrated)*"
    )


benchmark_text = (
    f"**Held-out benchmark (fixed 70/30 split):** "
    f"ETA tree MAE {model_metrics['eta_mae']:.2f} min, "
    f"R² {model_metrics['eta_r2']:.3f}; "
    f"late-risk logistic accuracy {model_metrics['late_accuracy']:.1%}, "
    f"recall {model_metrics['late_recall']:.1%}, "
    f"F1 {model_metrics['late_f1']:.3f}."
)

with gr.Blocks(title="Food Delivery ETA & Late-Risk Predictor") as demo:
    gr.Markdown(
        """
# Food Delivery ETA & Late-Risk Predictor

Enter an order's details to estimate its delivery time and flag potential
late-delivery risk. Predictions use a depth-7 decision tree and a logistic
regression classifier trained from the included project dataset.

The displayed ETA range is an empirical typical-error range, **not** a
calibrated prediction interval. Model results are educational benchmarks and
are not a guarantee of real-world delivery performance. This app uses
ZeroGPU only to satisfy Space hosting requirements; its scikit-learn models
run on the CPU, and each prediction requests a ZeroGPU slot.
"""
    )
    with gr.Row():
        city = gr.Dropdown(categories["city"], value=categories["city"][0], label="City")
        cuisine = gr.Dropdown(
            categories["cuisine"], value=categories["cuisine"][0], label="Cuisine"
        )
        weather = gr.Dropdown(
            categories["weather"], value=categories["weather"][0], label="Weather"
        )
        traffic = gr.Dropdown(categories["traffic"], value="Low", label="Traffic")
        time_of_day = gr.Dropdown(
            categories["time_of_day"],
            value=categories["time_of_day"][0],
            label="Time of day",
        )
    with gr.Row():
        distance_km = gr.Number(
            value=defaults["distance_km"],
            minimum=bounds["distance_km"][0],
            maximum=bounds["distance_km"][1],
            label="Distance (km)",
        )
        items_in_order = gr.Number(
            value=defaults["items_in_order"],
            minimum=bounds["items_in_order"][0],
            maximum=bounds["items_in_order"][1],
            precision=0,
            label="Items in order",
        )
        order_value_inr = gr.Number(
            value=defaults["order_value_inr"],
            minimum=bounds["order_value_inr"][0],
            maximum=bounds["order_value_inr"][1],
            precision=0,
            label="Order value (INR)",
        )
        prep_time_min = gr.Number(
            value=defaults["prep_time_min"],
            minimum=bounds["prep_time_min"][0],
            maximum=bounds["prep_time_min"][1],
            precision=0,
            label="Preparation time (min)",
        )
    with gr.Row():
        promised_time_min = gr.Number(
            value=defaults["promised_time_min"],
            minimum=bounds["promised_time_min"][0],
            maximum=bounds["promised_time_min"][1],
            precision=0,
            label="Promised time (min)",
        )
        is_weekend = gr.Radio(
            ["Weekday", "Weekend"], value="Weekday", label="Day type"
        )
        rider_rating = gr.Slider(
            1, 5, value=defaults["rider_rating"], step=0.1, label="Rider rating"
        )
        rider_active_orders = gr.Number(
            value=defaults["rider_active_orders"],
            minimum=bounds["rider_active_orders"][0],
            maximum=bounds["rider_active_orders"][1],
            precision=0,
            label="Rider's active orders",
        )
        restaurant_rating = gr.Slider(
            1,
            5,
            value=defaults["restaurant_rating"],
            step=0.1,
            label="Restaurant rating",
        )
    predict_button = gr.Button("Estimate delivery", variant="primary")
    prediction = gr.Markdown()
    predict_button.click(
        fn=predict_order,
        inputs=[
            city,
            cuisine,
            weather,
            traffic,
            time_of_day,
            distance_km,
            items_in_order,
            order_value_inr,
            prep_time_min,
            promised_time_min,
            is_weekend,
            rider_rating,
            rider_active_orders,
            restaurant_rating,
        ],
        outputs=prediction,
    )
    gr.Markdown(
        f"""
## Model benchmark

{benchmark_text}

The late-risk score is the classifier's probability estimate, which has not
been calibrated. Inputs are limited to ranges/categories observed in the
training data. Source code is MIT-licensed; the dataset is CC BY 4.0.
"""
    )


if __name__ == "__main__":
    demo.launch()
