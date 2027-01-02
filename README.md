---
title: Food Delivery ETA & Late-Risk Prediction
emoji: 🍔
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: 6.34.0
python_version: "3.10"
suggested_hardware: zero
app_file: app.py
license: other
short_description: Estimate delivery times and flag late-delivery risk.
---

# Food Delivery ETA & Late-Risk Prediction System

End-to-end analysis and prediction for food-delivery arrival times and late-order risk using Python, pandas, and scikit-learn.

**Repository:** https://github.com/mahwishsada/food-delivery-eta-late-risk-prediction-system
**Live app:** Not deployed yet. The repository is ready to publish as a Hugging Face Space.

## Project overview

The notebook cleans order data, explores delivery-time patterns, compares an ETA regressor with a mean baseline, benchmarks late-risk classifiers, and exposes a small example estimator.

On the saved 70/30 split (random state 42), the notebook reports:

| Task | Model | Held-out result |
| --- | --- | --- |
| ETA regression | Mean baseline | MAE 12.44 min, R² approximately 0 |
| ETA regression | Linear Regression | MAE 6.33 min, R² 0.742 |
| ETA regression | Decision Tree, depth 7 | MAE 5.53 min, R² 0.797 |
| Late risk | Always-on-time baseline | Accuracy 69.6%, late recall 0% |
| Late risk | Logistic Regression | Accuracy 88.9%, precision 84.8%, recall 77.3%, F1 0.809 |

The 30.4% late-order share is the held-out test-set prevalence, not a model score. Results are from one fixed split and should be treated as an initial benchmark, not a production guarantee. The ETA ranges in the notebook are error-band heuristics from the held-out set, not calibrated prediction intervals.

## Repository contents

- `Delivery_Predictor_Project.ipynb` — cleaning, analysis, model comparison, leakage demonstration, and example predictions.
- `app.py` — interactive Gradio application for ETA and late-risk predictions.
- `requirements.txt` — Python packages used by the notebook.
- `data/food_orders_project.csv` — source dataset used by the notebook.

## Run the app and notebook

Run the interactive app locally:

```bash
python -m pip install -r requirements.txt
python app.py
```

Then open the local URL printed by Gradio.

## Deploy as a Hugging Face Space

1. Create a **public Gradio Space** named `food-delivery-eta-late-risk-prediction-system` under the Hugging Face account. The Space README metadata is already configured for Gradio.
2. Authenticate with Hugging Face Git credentials (`hf auth login`), then push this repository to the Space:

   ```bash
   git remote add huggingface https://huggingface.co/spaces/Mahwishsada/food-delivery-eta-late-risk-prediction-system
   git push huggingface main
   ```

   If `huggingface` is already a remote, use `git remote set-url huggingface <Space Git URL>` instead.
3. Hugging Face installs `requirements.txt` and builds the Space. The app trains its models from `data/food_orders_project.csv` at startup. Its prediction callback uses the `spaces.GPU` decorator required by ZeroGPU, but the scikit-learn models themselves run on the CPU. Each prediction therefore requests a ZeroGPU slot without getting GPU acceleration; ZeroGPU quotas and queueing apply.

Run the notebook:

1. Install Python 3.10+ and the listed packages:

   ```bash
   python -m pip install -r requirements.txt
   ```

2. The provided dataset is already at `data/food_orders_project.csv`. The notebook also checks the current directory and `/content/food_orders_project.csv` for Colab compatibility.
3. Open `Delivery_Predictor_Project.ipynb` in Jupyter or upload it to Google Colab, then run all cells from top to bottom.

## Modeling and data notes

- `delivery_time_min` is the ETA target and is deliberately excluded from model features. The notebook demonstrates the resulting target leakage when it is added to the late-risk model; the artificial 96.8% accuracy is not a valid dispatch-time result.
- `promised_time_min` is retained because it is available at dispatch in this analysis. Its importance is predictive association, not evidence that changing promised times changes actual delivery duration. If the production promise is calculated from this same ETA model, remove or redefine it to avoid a circular feature.
- Median imputation, label normalization, duplicate removal, and filtering of implausible delivery times are performed before modeling. For a production evaluation, move learned preprocessing into training-only pipelines and validate across time or independent data to avoid optimistic leakage from a single random split.
- Late-risk thresholds should be selected with operations stakeholders based on the relative cost of missed late orders and false alarms; accuracy alone is insufficient.

## Dependencies

The notebook uses NumPy, pandas, Matplotlib, Seaborn, and scikit-learn. See `requirements.txt` for package declarations.

## Licenses

The project code and documentation are licensed under the MIT License in [`LICENSE`](LICENSE). The dataset is licensed separately under CC BY 4.0; see [`data/LICENSE.md`](data/LICENSE.md) for attribution instructions. These licenses do not replace the licenses of third-party dependencies.
