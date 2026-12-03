# Laboratory Work 1 — Core Libraries and Linear Learning Models

**Course:** Artificial Intelligence Systems\
**Environment:** Google Colab / Python 3\
**Compute device:** CPU\
**Status:** All 22 exercises completed; full notebook execution reported successful.

## 1. Objective

Explore the fundamental Python libraries used in machine learning, understand reproducibility and automatic differentiation, implement a linear regression workflow, and deploy a trained model through an interactive Gradio interface.

## 2. Tools and libraries

| Tool | Purpose |
| --- | --- |
| NumPy | Array creation, reshaping, aggregation, and standardization |
| pandas | Tabular data, filtering, sorting, derived columns, and CSV export |
| PyTorch | Tensors, automatic differentiation, gradient descent, and model training |
| Matplotlib | Data visualization and training diagnostics |
| Gradio | Interactive inference interface |
| Google Colab / Drive | Notebook execution and persistent artifact storage |

## 3. Completed exercises

| Exercises | Implementation |
| --- | --- |
| 1–2 | Random seed experiments and CPU/GPU availability checks |
| 3–7 | NumPy arrays, numerical sequences, matrices, Z-score normalization, and axis-wise sums |
| 8–9 | pandas filtering, sorting, and conditional grade assignment |
| 10–14 | PyTorch tensors, sequences, random values, autograd, and gradient descent |
| 15–16 | Sine curve and two-group scatter plot |
| 17–19 | Synthetic regression data, train/validation/test split, training, and visualization |
| 20 | Custom regression scenario, dataset generation, reusable functions, evaluation, and visualization |
| 21 | Model checkpoint serialization |
| 22 | Reloading the model and building a Gradio application |

### Reproducibility and environment

The notebook defines a common seed (`42`) for Python, NumPy, and PyTorch. Both CPU and Tesla T4 GPU availability were demonstrated; the actual computation device was explicitly set to CPU in both cases. The notebook mounts Google Drive to preserve generated artifacts across sessions.

### Demonstration regression model

The initial experiment generates 300 observations from `y = 2x + 1 + noise`, splits them into 210 training, 45 validation, and 45 test observations, and trains a one-input, one-output linear model with SGD and MSE for 100 epochs.

| Metric | First logged epoch | Final logged epoch |
| --- | ---: | ---: |
| Training MSE | 10.796704 | 1.026557 |
| Weight | 1.7971 | 1.9830 |
| Bias | -0.2009 | 1.0789 |

The fitted line approaches the generating relationship. These are training results, not held-out test metrics for the demonstration model.

![Demonstration regression training](screenshots/24_linear_regression_training_visualization.png)

## 4. Custom project — Veterinary Clinic Workload Prediction

The project explores how the number of daily patient appointments can be used to estimate a veterinarian's total working time. The scenario is inspired by veterinary clinic management, but the data are entirely synthetic.

### Dataset

The generating relationship is `y = 20x + 30 + ε`, where `x` is the number of appointments, `y` is the duration in minutes, and `ε` is Gaussian noise with mean 0 and standard deviation 15 minutes.

| Parameter | Value |
| --- | --- |
| Observations | 300 |
| Appointment range | 5–20, inclusive |
| Assumed time per appointment | 20 minutes |
| Assumed fixed daily workload | 30 minutes |
| Noise standard deviation | 15 minutes |
| Training / validation / test | 210 / 45 / 45 (70% / 15% / 15%) |

The CSV contains two columns: `appointments` and `work_duration_minutes`.

[View dataset](dataset.csv) · [Dataset generation screenshot](screenshots/25_custom_dataset_generation.png)

### Model and training

The implementation uses reusable `split_data()`, `train_linear_model()`, and `evaluate_model()` functions. Input standardization is calculated using the training subset only and applied to all three subsets to avoid leakage.

| Setting | Value |
| --- | --- |
| Architecture | `torch.nn.Linear(1, 1)` |
| Optimizer | SGD |
| Loss function | MSE |
| Learning rate | 0.05 |
| Epochs | 200 |
| Device | CPU |

The final model coefficients, converted back to the original input scale, are:

| Parameter | Generating value | Learned value |
| --- | ---: | ---: |
| Weight | 20.0000 | 19.8209 |
| Bias | 30.0000 | 35.3025 |

Approximate prediction equation: **ŷ = 19.8209x + 35.3025**.

| Loss | First logged epoch | Final epoch |
| --- | ---: | ---: |
| Training MSE | 73022.0703 | 218.7125 |
| Validation MSE | 74830.5859 | 161.3777 |

Validation loss reaches a lower value earlier in training before increasing slightly and stabilizing. The reported model uses the final epoch, rather than a selected best-validation checkpoint.

![Custom regression and learning curves](screenshots/28_custom_model_visualization.png)

### Test evaluation

The final model was evaluated on 45 held-out synthetic observations.

| Metric | Result |
| --- | ---: |
| MSE (min²) | 257.4697 |
| MAE (min) | 12.9181 |
| RMSE (min) | 16.0459 |
| R² | 0.9693 |

The mean absolute prediction error is about 13 minutes. The model explains approximately 96.93% of the target variation on this synthetic test set. This does not establish accuracy on real veterinary clinic data.

[Training output](screenshots/26_custom_model_training.png) · [Evaluation output](screenshots/27_custom_model_evaluation.png)

### Model checkpoint

`model.pt` stores the model state dictionary, input standardization statistics, architecture dimensions, input/output names, supported input range, and evaluation metrics. The Gradio interface reconstructs the architecture and loads this checkpoint on CPU before inference.

[Model checkpoint](model.pt) · [Checkpoint screenshot](screenshots/29_model_checkpoint.png)

## 5. Interactive Gradio application

**Lumi Veterinary Clinic — Workload Prediction** provides a slider for 5–20 daily appointments and returns the predicted workload in minutes and in hours and minutes. The interface uses the reloaded model and applies the saved standardization parameters before inference.

Example verified in the application: **10 appointments → 233.51 minutes (3 h 54 min, rounded).**

![Gradio application](screenshots/30_gradio_application.png)

The application is an educational prototype, not a validated clinical or staffing tool. The dataset contains 300 observations, of which 210 are used for training.

## 6. Running the laboratory

1. Open [linear_models_lab.ipynb](linear_models_lab.ipynb) in Google Colab (download or upload the notebook if needed).
2. Select a CPU runtime and connect to the session.
3. Run all cells in order, authorizing the Google Drive mount when prompted.
4. The notebook generates `dataset.csv`, trains the model, evaluates it, and saves `model.pt` in `/content/drive/MyDrive/ai_systems/lab1/`.
5. The final section installs Gradio, loads the saved checkpoint, and launches the interface. Use the generated link or notebook preview to test predictions.

The public Gradio URL is temporary and depends on the active runtime. No permanent hosted application is provided. CPU/GPU screenshots document the separate environment checks; GPU is not required for training this laboratory's models.

## 7. Execution evidence

All 30 screenshots are available in [screenshots/](screenshots/).

| Stage | Screenshots |
| --- | --- |
| Environment and reproducibility | [01](screenshots/01_colab_setup.png), [02](screenshots/02_seed_configuration.png), [03](screenshots/03_random_seed_experiment.png), [04](screenshots/04_cpu_runtime.png), [05](screenshots/05_gpu_runtime.png), [06](screenshots/06_google_drive_mount.png) |
| NumPy | [07](screenshots/07_numpy_arrays.png), [08](screenshots/08_numpy_sequences.png), [09](screenshots/09_numpy_matrices.png), [10](screenshots/10_numpy_normalization.png), [11](screenshots/11_numpy_reshape_sum.png) |
| pandas | [12](screenshots/12_pandas_filter_sort.png), [13](screenshots/13_pandas_grade_column.png) |
| PyTorch | [14](screenshots/14_pytorch_tensors.png), [15](screenshots/15_pytorch_sequences.png), [16](screenshots/16_pytorch_random_tensor.png), [17](screenshots/17_pytorch_autograd.png), [18](screenshots/18_pytorch_gradient_descent.png) |
| Matplotlib | [19](screenshots/19_matplotlib_sine_plot.png), [20](screenshots/20_matplotlib_scatter_plot.png) |
| Demonstration regression | [21](screenshots/21_linear_regression_raw_data.png), [22](screenshots/22_linear_regression_data_split.png), [23](screenshots/23_linear_regression_training.png), [24](screenshots/24_linear_regression_training_visualization.png) |
| Custom project | [25](screenshots/25_custom_dataset_generation.png), [26](screenshots/26_custom_model_training.png), [27](screenshots/27_custom_model_evaluation.png), [28](screenshots/28_custom_model_visualization.png), [29](screenshots/29_model_checkpoint.png), [30](screenshots/30_gradio_application.png) |

## 8. Conclusion

The laboratory demonstrates a complete linear regression workflow: synthetic data generation, reproducible preprocessing, training, independent test evaluation, model serialization, and interactive inference. The custom model recovered a relationship close to the generating equation and achieved an R² of 0.9693 on the synthetic test set.

## Reference

[Course laboratory assignment](https://fantkolja.github.io/ai-systems-lectures/labs/lab1/)
