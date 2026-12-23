"""Step 1: clean the raw incident table."""
import json

import pandas as pd

from . import config
from .utils import parse_raw_list

RAW_COLS = {
    "Alleged deployer of AI system": "deployer",
    "Alleged developer of AI system": "developer",
    "Alleged harmed or nearly harmed parties": "victims",
}
MISSING = {"unknown", "unclear", "n/a", "none"}
ALIASES = {"facebook": "meta", "open ai": "openai"}


def clean_entities(value, use_alias):
    out = []
    for item in parse_raw_list(value):
        name = str(item).strip(" '\"").lower().replace("-", " ").replace("_", " ")
        name = " ".join(name.split())
        if use_alias:
            name = ALIASES.get(name, name)
        if name and name not in MISSING:
            out.append(name)
    return list(dict.fromkeys(out))


def parse_report_ids(value):
    out = []
    for item in parse_raw_list(value):
        try:
            out.append(int(float(str(item).strip(" '\""))))
        except ValueError:
            continue
    return list(dict.fromkeys(out))


def main():
    df = pd.read_csv(config.INCIDENTS_CSV)
    clean = df[["incident_id", "date", "title", "description"]].copy()
    for raw, new in RAW_COLS.items():
        use_alias = new != "victims"
        clean[new] = df[raw].apply(lambda v: json.dumps(clean_entities(v, use_alias)))
    clean["report_ids"] = df["reports"].apply(lambda v: json.dumps(parse_report_ids(v)))

    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_csv(config.CLEAN_CSV, index=False)
    print("clean incidents:", clean.shape)
