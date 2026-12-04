# Artificial Intelligence Systems — Coursework

A repository of practical laboratory assignments for the **Artificial Intelligence Systems** course at Zhytomyr Polytechnic State University.

The coursework explores machine learning fundamentals, neural networks, language models, model optimization, fine-tuning, and retrieval-augmented generation (RAG).

## Laboratory works

| No. | Topic | Status |
| --- | --- | --- |
| 01 | [Core Libraries and Linear Learning Models](lab1/) | Completed |
| 02 | [From Raw Data to Neural Networks](lab2/) | Completed |

## Module control works

| No. | Topic | Status |
| --- | --- | --- |
| 01 | [AI Lecture Summarizer](mkr1/) | Completed |

## Laboratory 1 — Core Libraries and Linear Learning Models

**Veterinary Clinic Workload Prediction** is a linear regression experiment that estimates a veterinarian's daily workload from the number of patient appointments.

The project includes a reproducible synthetic dataset, a PyTorch model, evaluation on held-out data, and an interactive Gradio application.

- [Laboratory report and implementation details](lab1/README.md)
- [Jupyter notebook](lab1/linear_models_lab.ipynb)
- [Synthetic dataset](lab1/dataset.csv)
- [Trained model checkpoint](lab1/model.pt)
- [Execution screenshots](lab1/screenshots/)

## Laboratory 2 — From Raw Data to Neural Networks

**Abalone Ring Prediction** is a regression experiment focused on predicting the number of rings in abalone shells based on their physical characteristics.

Individual assignment: **Variant No. 10 — Abalone**.

The laboratory covers:

- Exploratory data analysis (EDA)
- Missing value and outlier analysis
- Feature engineering and feature selection
- One-hot encoding and feature standardization
- Multiple linear regression using PyTorch
- Comparison of two neural network architectures
- Hyperparameter tuning
- Training visualization with TensorBoard
- Model evaluation using MSE, RMSE, MAE, and R²
- Interactive model comparison using Gradio

Six models were trained and evaluated on the same test dataset.

### Model comparison

| Model | MSE | RMSE | MAE | R² |
| --- | ---: | ---: | ---: | ---: |
| nn_v2 | 4.5344 | 2.1294 | 1.4945 | 0.5427 |
| nn_v1 | 4.5346 | 2.1295 | 1.5125 | 0.5427 |
| nn_v5 | 4.5538 | 2.1340 | 1.5128 | 0.5408 |
| nn_v4 | 4.6070 | 2.1464 | 1.5365 | 0.5354 |
| linear | 4.8244 | 2.1964 | 1.5922 | 0.5135 |
| nn_v3 | 4.9799 | 2.2316 | 1.5597 | 0.4978 |

The best validation result was achieved by **nn_v5**, while **nn_v2** achieved the lowest test MSE, reducing it by approximately **6.01%** compared with multiple linear regression.

### Laboratory materials

- [Jupyter notebook](lab2/nn_task.ipynb)
- [Abalone dataset — Hugging Face](https://huggingface.co/datasets/mstz/abalone)
- [Trained model checkpoints](lab2/models/)
- [TensorBoard training logs](lab2/runs/)
- [Model evaluation results](lab2/results.csv)

## Technologies

Python · NumPy · pandas · PyTorch · scikit-learn · Matplotlib · Seaborn · Hugging Face Datasets · TensorBoard · Gradio · Google Colab · Git · GitHub

## Repository structure

```text
ai-systems-labs/
├── .gitignore
├── README.md
├── lab1/
│   ├── README.md
│   ├── linear_models_lab.ipynb
│   ├── dataset.csv
│   ├── model.pt
│   └── screenshots/
└── lab2/
    ├── nn_task.ipynb
    ├── models/
    │   ├── linear.pt
    │   ├── nn_v1.pt
    │   ├── nn_v2.pt
    │   ├── nn_v3.pt
    │   ├── nn_v4.pt
    │   └── nn_v5.pt
    ├── runs/
    │   ├── linear/
    │   ├── nn_v1/
    │   ├── nn_v2/
    │   ├── nn_v3/
    │   ├── nn_v4/
    │   └── nn_v5/
    └── results.csv
```

Additional laboratory directories will be added as the coursework progresses.


## Module Control Work 1 — AI Lecture Summarizer

**AI Lecture Summarizer** is an AI-powered application designed to automate the summarization of Ukrainian-language lecture materials and reduce the time required to prepare study notes.

The project includes an initial abstractive summarization approach and an improved extractive summarization algorithm based on sentence embeddings and cosine similarity.

The solution uses Python, PyTorch, Hugging Face Transformers, and the `ukr-models/uk-summarizer` model in Google Colab without paid APIs.

Experimental results demonstrate a reduction in average processing time from 82.00 to 2.43 seconds across three test texts, representing a 97.04% improvement in processing speed as measured by time reduction.

- [Module control work report](mkr1/report.md)
- [Project description and execution instructions](mkr1/solution/README.md)
- [Jupyter notebook](mkr1/solution/lecture_summarizer.ipynb)
- [Testing and evaluation screenshots](mkr1/evidence/)
- [Video demonstration](mkr1/demo.mp4)

## Running the notebooks

Open the relevant `.ipynb` file in [Google Colab](https://colab.research.google.com/), follow the environment setup instructions, and execute the cells in order.

Each notebook contains the implementation, explanations, experiments, and evaluation results for the corresponding laboratory assignment.

## Course materials

[Artificial Intelligence Systems — lectures and laboratory assignments](https://fantkolja.github.io/ai-systems-lectures/)

This repository is intended for educational purposes.
