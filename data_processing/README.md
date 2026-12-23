# Data processing

From the repository root:

    pip install -r data_processing/requirements.txt
    DATA_DIR=/path/to/data python -m data_processing.run_pipeline

| Step | File | What it does |
|---|---|---|
| 1 | clean_incidents.py | Cleans names and report IDs |
| 2 | split_data.py | Adds labels, stratified 80/20 split |
| 3 | embed_reports.py | Report embeddings and ID files |
| 4 | embed_fields.py | Title, description and entity embeddings |
| 5 | build_report_tensor.py | Padded report tensor and mask |
| 6 | make_labels.py | Label files (0-6) |
| 7 | verify.py | Row-count checks |

`AIID_final_data.csv` (incident_id, report_number, text) is an input; these scripts do not create it.
Do not commit the data folder: add `data/` to `.gitignore`.
