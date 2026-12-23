"""Run everything: python -m Training.run_all"""
from . import ablation_cv, baselines, evaluate_test, plots, sanity_checks, train_retrieval

if __name__ == "__main__":
    for step in (sanity_checks, train_retrieval, baselines, ablation_cv, evaluate_test, plots):
        print(f"\n=== {step.__name__} ===")
        step.main()
