# AI Incident Risk Domain Classification: Semantic Aggregation Networks (Models C & D)

![Semantic Aggregation Network Architecture](./architecture.svg)

## Aim & Objectives

* **Aim:** Recover the 7-domain **MIT AI Risk Repository** taxonomy from unstructured, multi-report narratives in the **AI Incident Database (AIID)** using dense semantic embeddings and Multiple Instance Learning (MIL).
* **Objectives:**
  1. Handle the right-skewed report distribution (mean `4.10`, median `2`, 95th pct `17`, 99th pct `33` reports/incident) using masked attention pooling over up to `R_MAX = 32` reports per incident.
  2. Fuse pooled news report embeddings with incident-level entity metadata (title, description, deployer, developer, victims) via frozen `BAAI/bge-base-en-v1.5` embeddings.
  3. Conduct an architectural ablation comparing end-to-end **Cross-Entropy (Model C)** against a **Decoupled Two-Stage InfoNCE Contrastive Pipeline (Model D)**.

## Dataset & Tensor Schema

To prevent data leakage, the dataset is strictly split by `incident_id` and stratified across the 7 MIT Risk Domains:

* **Total Labelled Incidents:** `1,496` (`1,196` Train / `300` Test)
* **Training Reports:** `4,896` reports (mean `4.09`/incident, 90th pct `9`, 99th pct `30`)
* **Encoder:** Frozen `BAAI/bge-base-en-v1.5` (`768`-dim, L2-normalized; long reports split into `400`-token chunks and averaged)

| Tensor | Dimensions (`N = 1,196` train / `300` test) | Data Type |
| :--- | :--- | :--- |
| **Report Tensor** | `(N, 32, 768)` | `float32` |
| **Report Mask** | `(N, 32)` | `bool` |
| **Title / Description / Deployer / Developer / Victims** | `(N, 768)` each | `float32` |

## Main Results

### 1. Overall Performance (Test Set: `300` Incidents | Majority Baseline: `37.7%`)

| Model | Test Accuracy | Macro-F1 (Main Run) | Macro-F1 (3-Seed Mean ± SD) |
| :--- | :---: | :---: | :---: |
| **LR Baseline** (`bge-base-en-v1.5`) | 78.0% | 0.648 | — |
| **Model C** (Attention MIL + Cross-Entropy) | **81.3%** | **0.674** | 0.654 ± 0.027 |
| **Model D** (Decoupled 2-Stage InfoNCE + CE) | 80.3% | 0.638 | 0.663 ± 0.007 |

### 2. Minority Class Recall & Ablation Findings

| Minority Risk Domain (Test Count) | LR Baseline | Model C (CE Only) | Model D (InfoNCE + CE) |
| :--- | :---: | :---: | :---: |
| **Class 5: Human-Computer Interaction** (`n = 8`) | 50.0% (4/8) | **50.0% (4/8)** | 37.5% (3/8) |
| **Class 6: Socioeconomic & Env. Harms** (`n = 5`) | 20.0% (1/5) | **20.0% (1/5)** | 0.0% (0/5) |

* **Key Takeaway:** **Model C** achieved the highest main-run accuracy (**81.3%**) and Macro-F1 (**0.674**). Adding InfoNCE contrastive alignment (**Model D**) yielded no reliable gain, showed validation instability (up to `0.728`), and degraded minority-class recall—causing Socioeconomic Harms to drop to **0%** as incidents bled into the broad *Class 7 (AI system safety)* semantic sink.
