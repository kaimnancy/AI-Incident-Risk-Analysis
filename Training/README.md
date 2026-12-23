# Training

From the repository root:

    pip install -r Training/requirements.txt
    DATA_DIR=/path/to/data python -m Training.run_all

| File | What it does |
|---|---|
| sanity_checks.py | Report tensor matches the report vectors |
| train_retrieval.py | Report pooling vs description and title (MRR) |
| baselines.py | Logistic regression ladder (cross-validation) |
| ablation_cv.py | Neural configs A-D (cross-validation) |
| two_stage.py | Config E model |
| evaluate_test.py | LR, C, D, E on the test set, 3 seeds |
| plots.py | Confusion matrices |

`DATA_DIR` must contain `Dataset/`, as written by `data_processing`.
