"""Paths and settings. Set DATA_DIR to the folder that holds your data."""
import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))

# Inputs
INCIDENTS_CSV = DATA_DIR / "aiid_data/mongodump_full_snapshot/incidents.csv"
LABELS_CSV = DATA_DIR / "aiid_data/mongodump_full_snapshot/classifications_MIT.csv"
REPORTS_CSV = DATA_DIR / "AIID_final_data.csv"   # incident_id, report_number, text

# Outputs
OUT_DIR = DATA_DIR / "Dataset"
CLEAN_CSV = OUT_DIR / "clean_incidents.csv"
SPLITS = ("train", "test")

def split_dir(split):
    return OUT_DIR / split.title()

def index_dir(split):
    return split_dir(split) / f"{split.title()} Index"

def emb_dir(split):
    return split_dir(split) / f"{split.title()} Vector Embeddings"

LABEL = "Risk Domain"
TEST_SIZE = 0.2
SEED = 0
MODEL_NAME = "BAAI/bge-base-en-v1.5"
CHUNK_TOKENS = 400
MAX_CHUNKS = 8
MAX_REPORTS = 32
ENTITY_COLS = ["deployer", "developer", "victims"]
