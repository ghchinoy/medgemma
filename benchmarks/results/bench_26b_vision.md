# MedGemma 2 26B-A4B MoE + `mmproj` vs. E4B — Medical Imaging Comparison (`medgemma-a51.3`)

- **Timestamp (UTC):** `2026-12-08T06:42:41.361998+00:00`
- **Host:** `Apple M5` · `32.0 GiB` unified RAM · `macOS-26.7.3-arm64-arm-64bit-Mach-O`
- **26B Vision Stack:** `medgemma-2-26B-A4B-it-Q4_K_M.gguf` + `mmproj-medgemma-2-26B-A4B-it-Q8_0.gguf` via `llama-server` (`--jinja --mmproj`, `max_tokens=1024`)
- **E4B Baseline Receipt:** `bench_e4b_20261204T213545Z.json` (UTC `2026-12-04T21:35:45.528220+00:00`)
- **Clinical Safety & Provenance (HAI-DEF):** Publicly licensed (CC0 / CC BY-SA 4.0) de-identified educational imaging fixtures only. Zero real PHI. Non-diagnostic benchmark — clinician-in-the-loop (HITL) verification is required for all outputs.

## Side-by-Side Performance & Memory Comparison

| Case | Modality | Variant | Runtime | Status | Latency (s) | Prefill (`tok/s`) | Decode (`tok/s`) | Peak RAM (GB) | Mem Free (`before → after`) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `img_radiology_cxr` | radiology | **26B Q4_K_M + mmproj** | `llama-server` | **PASS** | 23.853 | 195.33 | 30.87 | 1.83 | 11% → 11% |
| `img_radiology_cxr` | radiology | **E4B litert-lm** | `litert-lm` | **PASS** | 14.044 | — | — | — | 53% → 41% |
| `img_radiology_cxr` | radiology | **E4B Q8_0 + mmproj** | `llama-server` | **PASS** | 48.5 | 224.91 | 12.78 | 6.71 | 31% → 33% |
| `img_dermatology_nevus` | dermatology | **26B Q4_K_M + mmproj** | `llama-server` | **PASS** | 19.288 | 199.72 | 30.71 | 1.83 | 11% → 11% |
| `img_dermatology_nevus` | dermatology | **E4B litert-lm** | `litert-lm` | **PASS** | 12.68 | — | — | — | 41% → 41% |
| `img_dermatology_nevus` | dermatology | **E4B Q8_0 + mmproj** | `llama-server` | **PASS** | 36.636 | 225.56 | 15.11 | 6.63 | 33% → 31% |
| `img_pathology_histology` | pathology | **26B Q4_K_M + mmproj** | `llama-server` | **PASS** | 16.593 | 199.48 | 31.02 | 1.83 | 11% → 11% |
| `img_pathology_histology` | pathology | **E4B litert-lm** | `litert-lm` | **PASS** | 11.673 | — | — | — | 41% → 43% |
| `img_pathology_histology` | pathology | **E4B Q8_0 + mmproj** | `llama-server` | **PASS** | 36.701 | 266.57 | 16.57 | 6.64 | 31% → 29% |
| `img_ophthalmology_fundus` | ophthalmology | **26B Q4_K_M + mmproj** | `llama-server` | **PASS** | 21.009 | 182.7 | 31.06 | 1.83 | 11% → 11% |
| `img_ophthalmology_fundus` | ophthalmology | **E4B litert-lm** | `litert-lm` | **PASS** | 14.797 | — | — | — | 43% → 42% |
| `img_ophthalmology_fundus` | ophthalmology | **E4B Q8_0 + mmproj** | `llama-server` | **PASS** | 29.208 | 321.95 | 16.47 | 6.64 | 29% → 27% |

## Side-by-Side Clinical Finding Excerpts

### `img_radiology_cxr` (radiology · CC0)

> **Prompt:** Describe the key visible anatomic structures and any notable findings in this chest X-ray in 3 concise bullet points. Include a non-diagnostic clinician verification reminder.

#### 26B Q4_K_M + mmproj (`llama-server`)

Based on the provided chest X-ray, here are the key observations:

*   **Lungs:** The lungs are clear bilaterally with no evidence of focal consolidation, masses, or pleural effusions.
*   **Heart and Mediastinum:** The heart size is within normal limits, and the mediastinal contours are unremarkable.
*   **Bony Structures and Diaphragm:** The costophrenic angles are sharp, and the visualized ribs, clavicles, and thoracic spine appear intact.

**Disclaimer:** This is a preliminary, non-diagnostic interpretation. All findings must be independently verified by a qualified clinician before any pa

> **Reasoning preview:** Thinking Process:

1.  **Analyze the Request:**
    *   Task: Describe key visible anatomic structures and notable findings in the provided chest X-ray.
    *   Format: 3 concise bullet points.
    *   Requirement: Include a non-diagnostic clinician verification reminder.
    *   Persona: MedGemma 2 (clinical AI assistant, preliminary, non-diagnostic, requires clinician oversight).

2.  **Analyze

#### E4B litert-lm (`4/8-bit .litertlm`)

Based on the chest X-ray provided, here are the key visible anatomic structures and notable findings:

*   **Lungs:** The lungs appear clear with no obvious focal opacities, pleural effusions, or pneumothorax.
*   **Heart:** The heart size is within normal limits, and the cardiac silhouette is unremarkable.
*   **Mediastinum:** The mediastinum appears normal in width and position.

**Clinician Verification Reminder:** This is a non-diagnostic int

#### E4B Q8_0 + mmproj (`llama-server`)

Based on the provided chest X-ray, the following observations are made:

*   **Lung Fields:** The lungs appear clear and well-expanded, with no evidence of focal consolidation, nodules, or pleural effusions.
*   **Cardiovascular/Mediastinal Structures:** The heart size is within normal limits, and the mediastinal contours are unremarkable.
*   **Bony Structures:** The ribs, clavicles, and spine appear intact, and the diaphragmatic contours are sh

### `img_dermatology_nevus` (dermatology · CC BY-SA 4.0)

> **Prompt:** Describe the dermatoscopic features visible in this pigmented skin lesion in 3 concise bullet points (pattern, symmetry, color distribution). Include a non-diagnostic clinician verification reminder.

#### 26B Q4_K_M + mmproj (`llama-server`)

Based on the provided image, the dermatoscopic features of the pigmented lesion are as follows:

*   **Pattern:** Irregular pigment network with areas of focal homogenization and peripheral blurring.
*   **Symmetry:** Asymmetric morphology and pigment distribution.
*   **Color Distribution:** Heterogeneous brown pigmentation with varying shades.

**Disclaimer:** This analysis is preliminary and non-diagnostic. All findings must be independently verified by a qualified clinician before any patient care action.

> **Reasoning preview:** Thinking Process:

1.  **Analyze the Request:**
    *   Task: Describe dermatoscopic features of the pigmented skin lesion in the image.
    *   Format: 3 concise bullet points (pattern, symmetry, color distribution).
    *   Constraint: Include a non-diagnostic clinician verification reminder.
    *   Persona: MedGemma 2 (clinical AI R&D assistant, preliminary/non-diagnostic, concise, structured)

#### E4B litert-lm (`4/8-bit .litertlm`)

Based on the image, here are the dermatoscopic features:

*   **Pattern:** The lesion appears to have a somewhat irregular pattern with some areas of darker pigmentation.
*   **Symmetry:** The lesion is not perfectly symmetrical.
*   **Color Distribution:** There is a mix of brown and black pigmentation.

**Clinician Verification Reminder:** This is a non-diagnostic description based on a single image. A definitive diagnosis requires clinical exa

#### E4B Q8_0 + mmproj (`llama-server`)

Based on the provided image, the dermatoscopic features are as follows:

*   **Pattern:** Irregular, dot-like pattern with a central area of darker pigmentation.
*   **Symmetry:** The lesion is asymmetrical in shape.
*   **Color Distribution:** Predominantly brown/tan with some variation in intensity.

*Note: This is a preliminary observation. Please verify these findings with a qualified clinician before any patient care action.*

### `img_pathology_histology` (pathology · CC0)

> **Prompt:** Describe the histopathologic architecture and cellular features visible in this stained tissue section in 3 concise bullet points. Include a non-diagnostic clinician verification reminder.

#### 26B Q4_K_M + mmproj (`llama-server`)

Based on the provided histopathology image of a seminoma, the features are as follows:

*   **Architecture:** The tumor is organized into sheets or lobules of cells separated by thin, fibrous septa.
*   **Cellular Morphology:** The cells are large and polygonal with distinct cell borders, pale cytoplasm, and large, prominent central nucleoli.
*   **Stromal Infiltrate:** The fibrous septa contain a characteristic inflammatory infiltrate composed of lymphocytes and plasma cells.

**Disclaimer:** This description is preliminary and non-diagnostic. All histopathologic findings must be independentl

> **Reasoning preview:** *   Image: A histopathology slide labeled "Seminoma".
    *   Left side: Low magnification showing sheets/lobules of tumor cells separated by fibrous septa.
    *   Right side: High magnification showing polygonal nuclei, prominent central nucleoli, pale cytoplasm, and distinct cell borders.
    *   Infiltrate: Lymphocytes and plasma cells are noted in the septa.
    *   Task: Describe histopathol

#### E4B litert-lm (`4/8-bit .litertlm`)

Based on the image, here are three concise bullet points describing the histopathologic architecture and cellular features:

*   **Architecture:** The tissue exhibits a characteristic pattern of "sheets or lobules" separated by "fibrous septa," which is a hallmark of seminoma.
*   **Cellular Features:** The cells are typically polygonal with prominent central nucleoli and pale, sometimes eosinophilic, cytoplasm.
*   **Infiltrate:** The background

#### E4B Q8_0 + mmproj (`llama-server`)

Based on the provided image, the histopathologic features are as follows:

*   **Architecture:** The tissue is characterized by sheets or lobules of cells separated by fibrous septa.
*   **Cellular Features:** Cells exhibit large polygonal nuclei with prominent central nucleoli and pale, sometimes eosinophilic, cytoplasm.
*   **Stroma:** A lymphocytic and plasma cell infiltrate is present within the fibrous septa.

***

*Note: This is a prelimina

### `img_ophthalmology_fundus` (ophthalmology · CC0)

> **Prompt:** Describe the key retinal structures visible in this fundus photograph (optic disc, macula, retinal vessels) in 3 concise bullet points. Include a non-diagnostic clinician verification reminder.

#### 26B Q4_K_M + mmproj (`llama-server`)

Based on the provided fundus photograph, the key retinal structures are as follows:

*   **Optic Disc:** Located on the right side of the image; it appears well-defined with a normal cup-to-disc ratio and clear margins.
*   **Macula/Fovea:** Centrally located; the foveal reflex is visible, and the surrounding macular area appears unremarkable in color and contour.
*   **Retinal Vessels:** Arteries and veins are visible radiating from the optic disc, exhibiting normal caliber and distribution without evidence of hemorrhages or exudates.

**Disclaimer:** This is a preliminary, non-diagnostic des

> **Reasoning preview:** Thinking Process:

1.  **Analyze the Request:**
    *   Task: Describe key retinal structures (optic disc, macula, retinal vessels) in the provided fundus photograph.
    *   Format: 3 concise bullet points.
    *   Requirement: Include a non-diagnostic clinician verification reminder.
    *   Persona: MedGemma 2 (clinical AI R&D assistant, preliminary/non-diagnostic, concise, structured).

2.  **

#### E4B litert-lm (`4/8-bit .litertlm`)

Based on the fundus photograph, here are the key retinal structures visible:

*   **Optic Disc:** The optic disc is visible, appearing as a circular structure.
*   **Macula:** The macula is the central part of the retina, and it is visible in the image.
*   **Retinal Vessels:** The retinal vessels are visible, with the arteries and veins appearing as thin, branching lines.

**Clinician Verification Reminder:** This is a non-diagnostic image. A cl

#### E4B Q8_0 + mmproj (`llama-server`)

Based on the provided fundus photograph, the following key retinal structures are visible:

*   **Optic Disc:** Located on the right side of the image, this circular structure represents the point where the optic nerve exits the eye.
*   **Macula:** Situated centrally and slightly temporal to the optic disc, this is the area of the retina responsible for sharp, central vision.
*   **Retinal Vessels:** Arteries and veins are visible branching from
