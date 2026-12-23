"""Run all steps in order: python -m data_processing.run_pipeline"""
from . import (build_report_tensor, clean_incidents, embed_fields,
               embed_reports, make_labels, split_data, verify)

STEPS = [clean_incidents, split_data, embed_reports, embed_fields,
         build_report_tensor, make_labels, verify]


def main():
    for step in STEPS:
        print(f"\n=== {step.__name__} ===")
        step.main()


if __name__ == "__main__":
    main()
