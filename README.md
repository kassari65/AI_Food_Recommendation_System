# AiChef: AI-Powered Smart Food Recommendation System

[![Python](https://img.shields.io/badge/Python-3.10.x-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3.1--cpu-orange.svg)](https://pytorch.org/)
[![Ultralytics YOLO11](https://img.shields.io/badge/YOLO-v11n-00FFFF.svg)](https://docs.ultralytics.com/)
[![PhoBERT](https://img.shields.io/badge/NLP-PhoBERT--base--v2-yellowgreen.svg)](https://huggingface.co/vinai/phobert-base-v2)
[![Flask](https://img.shields.io/badge/Framework-Flask%203.1.2-black.svg)](https://flask.palletsprojects.com/)
[![Modal](https://img.shields.io/badge/Deploy-Modal%20Serverless-00E676.svg)](https://kassari65--aichef-food-recommendation-web.modal.run)
[![License](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](LICENSE)

> **Live Demo (Public Web):** https://kassari65--aichef-food-recommendation-web.modal.run *(Serverless on Modal — first load after 5 minutes of inactivity may take ~15–30 seconds for cold start).*

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [System Overview](#2-system-overview)
3. [Environment](#3-environment)
4. [Setup](#4-setup)
5. [Run & Verify](#5-run--verify)
6. [Configuration](#6-configuration)
7. [AI Model](#7-ai-model)
8. [Usage / API](#8-usage--api)
9. [Troubleshooting](#9-troubleshooting)
10. [References](#10-references)

---

## 1. Project Overview

AiChef is an intelligent culinary assistant designed for home cooks asking: *"What can I cook with the ingredients currently in my fridge?"* 
Users simply take or upload **1 to 5 photos** of raw food ingredients. The system detects and merges ingredients across all images via a fine-tuned **YOLOv11n** model, maps them to semantic representations via **PhoBERT**, and applies an **Explainable AI (XAI)** rule engine to rank **11,359 Vietnamese recipes** from Cookpad, returning the Top-10 best-matching dishes with human-readable rationales.

**Scope of Version 1.0:**
- Upload 1 or multiple ingredient images (up to 5 images per request) via web drag-and-drop or REST API.
- Automatic detection of 57 ingredient classes with annotated bounding boxes.
- Recipe ranking based on ingredient coverage, cooking time, and community likes.
- Plain-language explanation for every recommendation (matching items, missing ingredients to buy, and wasted ingredients).
- Safe fallback guardrails for edge cases (`condiment_only` rejection and `low_score` warnings).

> **Out of Scope (v1.0)**: User authentication, meal plan history, dietary restriction filters, and automated nutrition calculation.

---

## 2. System Overview

### Overview

![Overview](docs/pipeline.png)

---

## 3. Environment

Verify system specifications before initiating installation:

| Specification | Requirement / Verified Version | Notes |
|---|---|---|
| **Operating System** | Windows 10 / Windows 11 (64-bit) | Linux (Ubuntu 20.04+) and macOS compatible |
| **Python Runtime** | `Python 3.10.x` (Tested on `3.10.11`) | Do **not** use "latest Python" (e.g. 3.12+ may break wheel binary compatibility) |
| **Deep Learning Framework** | `torch==2.3.1+cpu` | Dedicated CPU build (GPU is not required for inference) |
| **Core Libraries** | `ultralytics==8.4.63`<br>`transformers==4.46.3`<br>`underthesea==9.5.0`<br>`flask==3.1.2`<br>`scikit-learn==1.7.2`<br>`numpy==1.26.4`<br>`pillow==11.3.0` | Exact pins defined in `requirements.txt` |
| **Database** | In-Memory JSON + Precomputed Pickle Cache | No external SQL/NoSQL database service required |
| **Pretrained Weights** | `models/best.pt` (~5.5 MB)<br>`vinai/phobert-base-v2` (~540 MB) | `best.pt` is included in the repository; PhoBERT auto-downloads on first run |
| **Hardware** | CPU $\ge$ 4 cores, RAM $\ge$ 8 GB, Storage $\ge$ 3 GB | RAM usage peaks at $\approx 2.5\text{ GB}$ with all models loaded |

---

## 4. Setup

All commands must be executed in your terminal (**PowerShell** on Windows or **Bash** on Linux/macOS) from the repository root directory.

### 1. Clone Repository
```powershell
git clone https://github.com/kassari65/AI_Food_Recommendation_System.git
cd AI_Food_Recommendation_System
```

### 2. Create and Activate Virtual Environment
```powershell
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
# python3 -m venv .venv
# source .venv/bin/activate
```
*Expected Result*: The prompt is prefixed with `(.venv)`.

### 3. Install Dependencies
To prevent pip from downloading oversized CUDA GPU wheels, install the official PyTorch CPU wheel first, followed by the project requirements:

```powershell
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Verify package installation:
```powershell
python -c "import torch, transformers, ultralytics, underthesea, flask; print('Environment status: OK | PyTorch:', torch.__version__)"
```
*Expected Output*:
```text
Environment status: OK | PyTorch: 2.3.1+cpu
```

### 4. Position the Cleaned Recipe Dataset
Ensure the cleaned Cookpad dataset is placed at `datasets/cookpad_dataset_cleaned.json`:

```powershell
# Create destination directory
mkdir datasets

# Copy file from local data backup if present:
copy data\cookpad_dataset_cleaned.json datasets\
```

Verify dataset presence:
```powershell
Test-Path datasets\cookpad_dataset_cleaned.json
```
*Expected Output*: `True`

---

## 5. Run & Verify

### 1. Test Recommendation Engine (CLI)
Before launching the web service, verify that PhoBERT, the dataset, and the vector cache initialize properly:

```powershell
python yolo_recipe_xai.py
```

*Expected Terminal Output*:
```text
 Loading PhoBERT model (Please wait)...
 AI loading complete!
📂 Loading Recipe Database JSON...
   ✅ After deduplication: 11359 unique recipes (from 15383 raw entries)
⚡ Loading vectors from cache (valid)...
   ✅ Loaded 11359 vectors successfully.

1. BẮP CẢI XÀO CÀ RỐT
   📊 Score: 12.0412 | ⏱️ 15 mins | ❤️ 25 likes
   ✅ Great! 2 ingredients [bắp cải, cà rốt] found in recipe!
```

> [!NOTE]
> **First Run Embedding Notice**: If `cache/recipe_vectors_cache.pkl` is not present, the script will automatically vectorize all 11,359 recipes using PhoBERT in batches of 50. This initial process takes approximately **30–90 minutes on CPU**. All subsequent runs load the cached vectors in **under 5 seconds**.

### 2. Start the Web Server
Launch the Flask backend server:

```powershell
python app.py
```

*Expected Startup Output*:
```text
 Loading YOLO model...
 YOLO loaded successfully!

🌐 Web demo running at: http://localhost:5000
 * Running on all addresses (0.0.0.0)
 * Running on http://127.0.0.1:5000
```

### 3. Verify via Browser & API
1. Open your browser and navigate to **`http://localhost:5000`**.
2. Verify that the **AiChef** web dashboard loads, displaying the upload drop-zone.
3. In a separate terminal, test the prediction endpoint directly:

```powershell
curl.exe -X POST http://127.0.0.1:5000/api/predict -F "image=@data/Food Ingredient Recognition.v4i.yolov11/test/images/apple_31_jpg.rf.cc72f5624c64f7ce2d3edf59687fe13a.jpg"
```

*Expected JSON Response Structure*:
```json
{
  "ingredients": ["táo"],
  "annotated_image": "data:image/jpeg;base64,/9j/4AAQSkZJRg...",
  "cold_start_type": null,
  "message": "Phát hiện 1 nguyên liệu!",
  "recipes": [...]
}
```

### 4. Deploy Public Web Demo on Modal (Optional)
The repository includes [`modal_app.py`](modal_app.py) to deploy the Flask app as a public serverless endpoint on [Modal](https://modal.com) (pre-baking `vinai/phobert-base-v2`, `models/best.pt`, dataset, and vector cache into the container image):

```powershell
pip install modal
python -m modal setup
python -m modal deploy modal_app.py
```

*Expected Public URL*:
```text
https://kassari65--aichef-food-recommendation-web.modal.run
```

---

## 6. Configuration

All operational constants and paths are centrally declared within `app.py` and `yolo_recipe_xai.py`:

| Parameter | Location | Default Value | Description |
|---|---|---|---|
| `YOLO_MODEL_PATH` | `app.py` | `models/best.pt` | File path to fine-tuned YOLO11n weights |
| `CONFIDENCE_THRESHOLD` | `app.py` | `0.25` | Minimum bounding-box confidence to accept an ingredient |
| `MAX_CONTENT_LENGTH` | `app.py` | `32 * 1024 * 1024` (32 MB) | Maximum total upload payload size (up to 5 images) |
| `MAX_IMAGES` | `app.py` | `5` | Maximum number of images accepted per request |
| `UPLOAD_FOLDER` | `app.py` | `uploads/` | Temporary file buffer (deleted immediately post-inference) |
| `ANNOTATED_FOLDER` | `app.py` | `static/annotated/` | Legacy folder; `/api/predict` returns annotated images inline as base64 data URIs for stateless multi-container compatibility |
| `DATASET_PATH` | `yolo_recipe_xai.py` | `datasets/cookpad_dataset_cleaned.json` | Path to cleaned Cookpad recipe database |
| `CACHE_PATH` | `yolo_recipe_xai.py` | `cache/recipe_vectors_cache.pkl` | Binary cache storing 11,359 $\times$ 768 vector embeddings |
| `META_PATH` | `yolo_recipe_xai.py` | `cache/recipe_vectors_cache.meta.json` | Cache integrity check (`num_dishes` match; cross-platform safe across Windows/Linux) |
| `BATCH_SIZE` | `yolo_recipe_xai.py` | `50` | Batch checkpoint frequency during initial offline vectorization |
| `TOP_K` | `app.py` | `10` | Number of ranked recipe candidates returned to client |
| `HOST` / `PORT` | `app.py` | `0.0.0.0` / `5000` | Local Flask binding interface and port |
| `cpu` / `memory` / `scaledown_window` | `modal_app.py` | `2.0` / `4096 MB` / `300s` | Modal serverless container resources and idle keep-warm duration |

---

## 7. AI Model

### Model Architecture & Specs

| Property | Computer Vision Subsystem | Semantic NLP Subsystem |
|---|---|---|
| **Model Name** | **YOLO11n** (`models/best.pt`) | **PhoBERT-base-v2** (`vinai/phobert-base-v2`) |
| **Task** | Real-time multi-ingredient object detection | Contextual semantic sentence embedding |
| **Input** | RGB image, automatically resized to $640 \times 640$ | Vietnamese text (`title + ingredients`), max length 256 tokens |
| **Output** | Coordinate boxes, class labels, confidence scores | 768-dimensional dense vector (`[CLS]` pooling) |
| **Pretrained Weights** | Ultralytics YOLO11n backbone | VinAI PhoBERT-base-v2 Hugging Face repository |
| **Training Dataset** | Ingredient Dataset — Roboflow Food Ingredient Recognition v4 (11,705 train images) | 15,383 Cookpad Vietnam curated recipes |
| **Threshold** | $\ge 0.25$ detection confidence | Cosine similarity scalar $[0.0, 1.0]$ |

### Training Performance (YOLO11n on Tesla T4, 100 Epochs)

* **Precision (B)**: `0.797`
* **Recall (B)**: `0.758`
* **mAP@50**: `0.826`
* **mAP@50-95**: `0.550`

### Hybrid Ranking & XAI Rule Engine

$$\text{Total Score} = \text{Rule Score} + 0.05 \times \text{Cosine Similarity}$$

* **Semantic Embedding**: Acts as a contextual tiebreaker ($\times 0.05$).
* **Rule Engine**: Dominates scoring to enforce realistic cooking constraints:

| Rule Type | Scoring Condition | Point Adjustment | User-Facing Explanation |
|---|---|---|---|
| **Ingredient Match (Combo)** | $n$ detected ingredients present in recipe | $+\sum_{i=0}^{n-1} 5.0 \times 1.5^i$ (1: $+5$, 2: $+12.5$, 3: $+23.75$) | `✅ Great! n ingredients [...] found in recipe!` |
| **Wasted Ingredient Penalty** | Detected ingredient omitted from recipe | $-3.0$ per unused item | `⚠️ Wasted ingredient: [...] is not used.` |
| **Missing General Ingredient** | Recipe ingredient missing from input | $-0.3$ per missing item | `➖ k recipe ingredients not in your basket.` |
| **Missing Core Ingredient** | Recipe main ingredient missing from input | $-1.5$ per missing item | `🛒 Missing k core ingredients (you have a/b)...` |
| **Low Core Coverage** | $< 50\%$ core ingredient coverage ($\ge 3$ core items) | $-5.0$ flat penalty | Demotes recipes requiring unprovided proteins |
| **Popularity Bonus** | Community likes $> 20$ / $> 5$ | $+0.002$ / $+0.001$ | `❤️ / 👍 Community favorite` |
| **Speed Bonus** | Cooking duration $\le 30$ / $\le 90$ mins | $+0.002$ / $+0.001$ | `⏱️ Quick preparation` |

### Cold-Start & Edge Case Handling
* **`condiment_only`**: When detected items belong exclusively to spices (`tỏi`, `gừng`, `hành tây`, `tiêu`), the engine returns an empty recipe list with a prompt asking the user to add primary ingredients (meat, fish, or vegetables).
* **`low_score`**: When even the Top-1 recipe has $\text{Total Score} < 0$, results are returned with an explicit warning regarding poor ingredient compatibility.

### Known Model Limitations
* Vocabulary bounded to 57 supported classes; exotic mushrooms, offal, or processed goods are ignored.
* Exact substring matching may cause minor false-positive overlaps (e.g. `ớt` inside `ớt chuông`).
* Cooking times in Cookpad data were partly imputed using TF-IDF median estimation and serve as guidelines only.
* `vinai/phobert-base-v2` (~540 MB) contributes primarily as a semantic tiebreaker (`0.05` weight) and fallback; replacing it with a lighter bi-encoder or TF-IDF/BM25 is a planned optimization to reduce RAM and serverless cold-start latency.

---

## 8. Usage / API

### Web Interface Workflow
1. Open the public demo at **https://kassari65--aichef-food-recommendation-web.modal.run** (or `http://localhost:5000` locally).
2. Drag and drop or browse for **1 to 5 images** (`.jpg`, `.jpeg`, `.png`, total $\le 32\text{ MB}$).
3. Inspect the rendered image(s) containing labeled bounding boxes and the merged list of detected ingredients.
4. Review Top-10 recipe cards showing matching percentages, cook time, and like count.
5. Click any card to open the modal containing detailed step-by-step instructions, or click **Home** / **AiChef** to return to the home screen.

### REST API Documentation

#### `POST /api/predict`
Uploads 1 to 5 ingredient photos and returns merged detected objects along with ranked recipes.

* **Method**: `POST`
* **Content-Type**: `multipart/form-data`
* **Form Field**: `images` (1–5 binary files; single-file `image` field is also supported for backward compatibility)

**Sample Request (Single or Multiple Images)**:
```bash
# Single image
curl -X POST http://127.0.0.1:5000/api/predict \
  -F "image=@samples/fridge_items.jpg"

# Multiple images (up to 5)
curl -X POST http://127.0.0.1:5000/api/predict \
  -F "images=@samples/cabbage.jpg" \
  -F "images=@samples/carrot.jpg"
```

**Sample Response (HTTP 200 OK)**:
```json
{
  "ingredients": ["bắp cải", "cà rốt"],
  "annotated_image": "data:image/jpeg;base64,/9j/4AAQSkZJRg...",
  "annotated_images": [
    "data:image/jpeg;base64,/9j/4AAQSkZJRg...",
    "data:image/jpeg;base64,/9j/4AAQSkZJRg..."
  ],
  "image_count": 2,
  "cold_start_type": null,
  "message": "Phát hiện 2 nguyên liệu từ 2 ảnh!",
  "recipes": [
    {
      "title": "Bắp cải xào cà rốt",
      "total_score": 12.0412,
      "rule_bonus": 12.0,
      "semantic_score": 0.8247,
      "likes_count": 25,
      "cook_time": 15,
      "ingredients": ["1/2 bắp cải", "1 củ cà rốt", "tỏi, hạt nêm, dầu ăn"],
      "steps": ["Rửa sạch rau củ...", "Phi thơm tỏi và xào chín tới..."],
      "image_url": "https://img-global.cpcdn.com/recipes/...",
      "explanations": [
        "✅ Tuyệt vời! 2 nguyên liệu [bắp cải, cà rốt] có trong công thức!",
        "❤️ 25 lượt thích — cộng đồng đã thử và khen!",
        "⏱️ Nhanh: 15 phút."
      ]
    }
  ]
}
```

**HTTP Status Codes**:
* `200 OK`: Request succeeded.
* `400 Bad Request`: Missing image file or exceeding 5 images (`{"error": "Chỉ hỗ trợ tối đa 5 ảnh mỗi lần tải lên"}`).
* `413 Payload Too Large`: Total upload payload exceeds 32 MB limit.
* `500 Internal Server Error`: Server processing or model failure (`{"error": "Lỗi xử lý: <message>"}`).

---

## 9. Troubleshooting

| Error Code / Message | Probable Cause | Exact Solution |
|---|---|---|
| `FileNotFoundError: ... datasets\cookpad_dataset_cleaned.json` | The dataset file was not moved into `datasets/` | Run `mkdir -p datasets` and copy `data\cookpad_dataset_cleaned.json` into `datasets/`. |
| `ModuleNotFoundError: No module named '...'` | Virtual environment is inactive or dependencies uninstalled | Run `.venv\Scripts\activate` (or `source .venv/bin/activate`) followed by `pip install -r requirements.txt`. |
| `OSError: We couldn't connect to 'https://huggingface.co'` | Initial download of PhoBERT requires an active internet connection | Connect to the internet during the first run. After the initial download, launch offline using `$env:HF_HUB_OFFLINE="1"`. |
| Process hangs on `🔄 Bắt đầu nhúng 11359 công thức...` | Vector cache (`cache/*.pkl`) is absent or `num_dishes` in `cache/*.meta.json` does not match | Allow the initial batch embedding process to complete (30–90 min on CPU) or place the matching `cache/*.pkl` + `.meta.json` files in `cache/`. |
| Modal public URL takes 15–30s on first open | Serverless container scaled to zero after 5 min idle and is reloading PhoBERT + YOLO + cache | Wait for the initial cold start to finish; subsequent requests within 5 minutes respond in ~1–2 seconds. |
| `ModuleNotFoundError: No module named 'numpy._core'` | Cache `.pkl` was serialized on NumPy 2.x while runtime uses NumPy 1.x | Ensure `numpy==1.26.4` is installed, or delete the `cache/` folder to regenerate. |
| `FileNotFoundError: ... models\best.pt` | YOLO weight file missing from repository clone | Restore the weight file from Git: `git checkout models/best.pt`. |
| `OSError: [WinError 10048] / Port 5000 already in use` | Another process is occupying local port 5000 | Terminate the existing process via PowerShell: `Get-Process -Id (Get-NetTCPConnection -LocalPort 5000).OwningProcess \| Stop-Process -Force` or change the port parameter in `app.py`. |
| *"Không phát hiện nguyên liệu nào trong ảnh"* | Low contrast, blur, confidence $< 0.25$, or unsupported ingredient | Capture well-lit, isolated ingredients. Refer to the 57 supported classes defined in `app.py`. |
| `UnicodeEncodeError` in Windows Console | Terminal code page does not default to UTF-8 | Execute `$env:PYTHONIOENCODING="utf-8"` or run `chcp 65001` before executing Python scripts. |

---

## 10. References

1. **Ultralytics YOLO11**: Jocher, G., & Chaurasia, A. (2024). *Ultralytics YOLO11 Architecture and Models*. [https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics).
2. **PhoBERT**: Nguyen, D. Q., & Nguyen, A. T. (2020). *PhoBERT: Pre-trained language models for Vietnamese*. Findings of the Association for Computational Linguistics: EMNLP 2020, pp. 1037–1042.
3. **Underthesea NLP**: Vu, H., et al. (2022). *Underthesea: Vietnamese Natural Language Processing Toolkit*. [https://github.com/undertheseanlp/underthesea](https://github.com/undertheseanlp/underthesea).
4. **Food Ingredient Recognition Dataset**: Roboflow Universe. (2024). *Food Ingredient Recognition v4 Dataset (CC BY 4.0)*. [https://universe.roboflow.com/test-image-preprocessing/food-ingredient-recognition-51ngf/dataset/4](https://universe.roboflow.com/test-image-preprocessing/food-ingredient-recognition-51ngf/dataset/4).
5. **Cookpad Vietnam**: Cookpad Inc. (2024). *Community Recipe Sharing Platform*. [https://cookpad.com/vn](https://cookpad.com/vn).
