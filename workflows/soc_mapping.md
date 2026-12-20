# SOC-2018 `29-1000` Clinical AI Mapping & Preclinical Boundary

Grounded in `~/projects/knot-taxonomies/bundles/soc-2018/` and `bundles/onet/`.

## 1. Clinical AI Scope (`medgemma` — SOC-2018 `29-1000`)

All prototypes in `workflows/` are scoped to **SOC-2018 `29-1000` (Healthcare Diagnosing or Treating Practitioners)** operating with mandatory **clinician-in-the-loop (HITL)** verification gates under Google's HAI-DEF non-diagnostic framing:

| Prototype | Primary Clinical Task | Mapped SOC-2018 / O*NET Occupations | HITL Verification Gate |
| :--- | :--- | :--- | :--- |
| [`workflows/clinical_calc.py`](clinical_calc.py) | Deterministic clinical score calculation (`CHA2DS2-VASc`, `CURB-65`, `CKD-EPI 2021 eGFR`) | `29-1212.00` Cardiologists · `29-1214.00` Emergency Medicine Physicians · `29-1216.00` General Internal Medicine Physicians | Typed argument audit + deterministic Python execution + explicit clinician sign-off flag |
| [`workflows/guideline_rag.py`](guideline_rag.py) | Structured clinical guideline lookup with mandatory `[Source: ID]` citations | `29-1215.00` Family Medicine Physicians · `29-1216.00` General Internal Medicine Physicians · `29-1214.00` Emergency Medicine Physicians | Programmatic citation-grounding verifier (rejects ungrounded source IDs) + clinician review |
| [`workflows/ehr_summary.py`](ehr_summary.py) | Structured synthetic FHIR R4 EHR summarization & medication-renal safety flagging | `29-1216.00` General Internal Medicine Physicians · `29-1215.00` Family Medicine Physicians | Resource-ID provenance checklist (`Patient/...`, `Condition/...`, `Observation/...`) + clinician sign-off |
| [`workflows/extract_verify.py`](extract_verify.py) | Split neuro-symbolic clinical verification (Prior Auth readiness, pre-op contrast clearance, clinical trial pre-screening, pulmonology referral intake) | `29-1215.00` Family Medicine · `29-1216.00` Internal Medicine · `29-1212.00` Cardiology · `29-1224.00` Radiology | Dual-span conflict promotion + deterministic verbatim-span & `max_age_days` gates + offline HTML clinician audit (`workflows/report_html.py`) + clinician sign-off |
| [`workflows/hybrid_fhir_verify.py`](hybrid_fhir_verify.py) | Hybrid structured FHIR R4 (deterministic labs/dates/meds) + MedGemma 2 narrative note verification | `29-1216.00` General Internal Medicine · `29-1224.00` Radiology · `29-1214.00` Emergency Medicine | Zero-LLM FHIR `Observation/ID` date math + cross-source FHIR vs. note contradiction detection (`CLINICIAN_REVIEW`) + unified HITL gate |
| `benchmarks/bench_e4b.py` *(multimodal)* | Medical imaging comprehension across radiology, dermatology, pathology, ophthalmology | `29-1224.00` Radiologists · `29-1213.00` Dermatologists · `29-1222.00` Pathologists · `29-1211+` Ophthalmology | Non-diagnostic research benchmark on CC0 / CC BY-SA 4.0 de-identified samples only |

---

## 2. Explicit Boundary vs. Preclinical Modeling (`cellgemma` — SOC-2018 `19-1000`)

| Dimension | `medgemma` (This Repository) | `cellgemma` (Sibling Repository) |
| :--- | :--- | :--- |
| **SOC-2018 Major Group** | **`29-1000` Healthcare Diagnosing or Treating Practitioners** | **`19-1000` Life, Physical, and Social Science Occupations** (`19-1021` Biochemists/Biophysicists, `19-1042` Medical Scientists) |
| **Model Family** | MedGemma 2 (`26B-A4B MoE`, `E4B`) — clinical text, imaging, tool calling | CellGemma (`google/cellgemma-e4b`) — single-cell perturbation & DEG prediction |
| **Data Domain** | Synthetic clinical vignettes, synthetic FHIR R4 bundles, public de-identified medical images | Single-cell RNA-seq (`AnnData .h5ad`), SMILES drugs, CRISPR knockdowns, Enrichr pathways |
| **Oversight Gate** | Clinician-in-the-loop (HITL) verification; non-diagnostic HAI-DEF framing | Wet-lab experimental validation; *in silico* research hypotheses only |
