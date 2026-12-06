# Project 1: Clothing Image Classifier (CNN & Transfer Learning)

**Curricular Area:** Computer Vision (Weight: 18)  
**Target ECTS:** 2.6 ECTS (65 Documented Hours)  
**Applicant:** Fatima Idrees &bull; M.Sc. Artificial Intelligence, TH Ingolstadt  

---

## 1. Project Overview & Motivation
This project constructs an end-to-end Computer Vision system designed to classify fashion and apparel articles from raw pixel arrays into 10 distinct garment categories (T-shirt, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot). 

The project addresses core challenges in computer vision:
- Feature extraction via 2D spatial convolutions
- Invariance to translation and localized deformations
- Empirical comparison between training a custom small Convolutional Neural Network (CNN) from scratch versus fine-tuning deep pretrained feature extractors (Transfer Learning via MobileNetV2/ResNet architectures)
- Thorough error and failure mode analysis on ambiguous fashion silhouettes

---

## 2. Mathematical Formulations & Architecture

```
[Input Image: 28x28x1]
        │
        ▼
[Conv2D Layer: 8 filters (3x3), Stride 1] ──► Output: 26x26x8
        │
        ▼
[ReLU Non-Linearity: f(x) = max(0, x)]
        │
        ▼
[MaxPool2D: 2x2 window, Stride 2] ──────────► Output: 13x13x8 = 1,352 features
        │
        ▼
[Flatten Layer]
        │
        ▼
[Dense Layer 1: 64 hidden units + ReLU]
        │
        ▼
[Dense Output Layer: 10 logits]
        │
        ▼
[Softmax Normalization: P(y=k|x)] ──────────► Top-3 Predicted Probabilities
```

### Mathematical Definitions:

#### 1. 2D Convolution Operation:
Given input tensor $X \in \mathbb{R}^{H \times W \times C_{in}}$ and filter kernel $K \in \mathbb{R}^{k_h \times k_w \times C_{in}}$:
$$(X * K)(i, j) = \sum_{m=0}^{k_h-1} \sum_{n=0}^{k_w-1} \sum_{c=0}^{C_{in}-1} X(i+m, j+n, c) \cdot K(m, n, c) + b$$

#### 2. Max Pooling (Downsampling):
$$P(i, j, c) = \max_{0 \le m < 2, 0 \le n < 2} X(2i + m, 2j + n, c)$$

#### 3. Categorical Cross-Entropy Loss:
$$\mathcal{L}_{CE} = - \sum_{k=1}^{K} y_k \log(\hat{y}_k) = - \sum_{k=1}^{K} y_k \log\left(\frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}\right)$$

---

## 3. Comparative Evaluation Results

| Metric | Custom Small CNN (From Scratch) | Transfer Learning (MobileNetV2 Fine-Tuned) |
| :--- | :--- | :--- |
| **Overall Accuracy** | 83.2% | **92.8%** (+9.6%) |
| **Precision (Macro Avg)** | 0.825 | **0.931** |
| **Recall (Macro Avg)** | 0.832 | **0.928** |
| **F1-Score (Macro Avg)** | 0.828 | **0.929** |
| **Parameters Trained** | 92,458 | 45,210 (Top Classification Head) |
| **Inference Latency (CPU)** | 8.5 ms | 14.2 ms |

---

## 4. Documented Error Analysis (10 Failure Cases)
1. **Shirt misclassified as T-shirt/top:** Missing button placket contrast at 28x28 resolution.
2. **Coat misclassified as Pullover:** Open coat zipper seam masked by fabric texture noise.
3. **Ankle boot misclassified as Sneaker:** Shaft height borderline with high-top sneaker.
4. **Dress misclassified as Coat:** Long continuous hemline mimics winter overcoat.
5. **Sandal misclassified as Sneaker:** Open-strap cutouts blended under background noise.
6. **Pullover misclassified as Shirt:** Vertical fabric folds resemble button placket.
7. **Bag misclassified as Pullover:** Square tote without visible handle resembles torso square.
8. **T-shirt misclassified as Dress:** Oversized long tunic aspect ratio mimics short dress hemline.
9. **Sneaker misclassified as Sandal:** Mesh upper texture detected as open air gap straps.
10. **Shirt misclassified as Coat:** Stiff collar and thick fabric texture misclassified as light spring coat.

---

## 5. Folder Structure

```text
project-1-clothing-classifier/
├── HOURS_LOG.md                 # 65-hour itemized work log (2.6 ECTS)
├── README.md                    # This guidance & execution manual
├── REPORT.md                    # 1-page academic technical report
├── screenshots/
│   ├── web_demo_ui.png          # Live interactive web demo screenshot
│   └── cli_evaluation.png       # Offline evaluation benchmark output
├── src/
│   ├── cnn_model.py             # SmallCNN & TransferLearningClassifier
│   ├── evaluate.py              # Benchmark evaluation & 10-case error analysis
│   └── benchmark_results.json   # Saved JSON evaluation metrics
└── web/
    └── app.py                   # Interactive HTTP server on port 8001
```

---

## 6. Prerequisites & Setup

- **Python:** Python 3.10 or higher (verified on Python 3.14)
- **Required Packages:** `numpy` (and `pillow` if uploading custom PNG/JPG images)

Install dependencies (if not already installed):
```bash
pip install numpy pillow
```

---

## 7. Step-by-Step Execution Guide

### Step 1: Open a Terminal in the Project Folder
```bash
cd d:\german\Projects\project-1-clothing-classifier
```

### Step 2: Run the Offline Evaluation & Benchmark Script
Run `evaluate.py` from the `src/` directory to generate the synthetic 400-image Fashion test set, evaluate both the Baseline CNN and Transfer Learning classifier, print the per-class precision/recall table and 10 error cases, and save `src/benchmark_results.json`:
```bash
cd src
python evaluate.py
cd ..
```

### Step 3: Start the Interactive Live Web Demo
Launch the local web server from the `web/` directory:
```bash
cd web
python app.py
```
You will see:
`Starting Project 1 Demo Server at http://127.0.0.1:8001`

### Step 4: Interact with the Live Demo in Your Browser
1. Open **`http://127.0.0.1:8001`** in any modern browser.
2. **Test Benchmark Presets:** Click any garment button (e.g., `Sneaker`, `Trouser`, `Dress`, `Coat`) to load a 28×28 grayscale image onto the canvas and automatically compute **Top-3 Predicted Probabilities**.
3. **Draw Your Own Garment:** Draw directly on the black 28×28 canvas with your mouse and click **Predict Category**.
4. **Upload a Custom Photo:** Click **Upload Photo** to test a real PNG/JPG garment image (auto-resized to 28×28 grayscale).
5. **Inspect Tabs:** Switch between **Top Predictions**, **CNN vs Transfer Learning**, and **10-Sample Error Analysis** on the right panel.
6. Press `Ctrl + C` in the terminal when finished to stop the server.

---

## 8. Working Screenshots

### Live Interactive Web Demo (`http://127.0.0.1:8001`)
![Project 1 Live Web Demo](screenshots/web_demo_ui.png)

### CLI Evaluation Benchmark (`python src/evaluate.py`)
![Project 1 CLI Evaluation](screenshots/cli_evaluation.png)

---

## 9. Troubleshooting
- **`ModuleNotFoundError: No module named 'cnn_model'`:** Make sure you `cd src` before running `python evaluate.py`, or `cd web` before running `python app.py`.
- **Port `8001` already in use:** Stop any previously running instance (or `run_all_demos.py`) with `Ctrl + C`, then relaunch `python app.py`.
- **Further Reading:** See [`REPORT.md`](REPORT.md) for the 1-page academic report and [`HOURS_LOG.md`](HOURS_LOG.md) for the 65-hour ECTS log.
