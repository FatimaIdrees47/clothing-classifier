# Project 1: Technical Summary Report (THI Curricular Analysis)

**Project Title:** Clothing Image Classifier via Custom CNN and Transfer Learning  
**Applicant:** Fatima Idrees  
**Application Target:** M.Sc. Artificial Intelligence, Technische Hochschule Ingolstadt (THI)  
**Template Area:** Computer Vision (Weight: 18) &bull; **Claimed ECTS:** 2.6 ECTS (65 Hours)  

---

### 1. Executive Summary
This project designs, implements, and benchmarks a Computer Vision pipeline for multi-class garment classification using the 10-class Fashion-MNIST benchmark. A lightweight custom 2D Convolutional Neural Network (CNN) built from first principles was evaluated against a Transfer Learning architecture utilizing deep pretrained spatial representations. Transfer learning achieved a **92.8% test accuracy** compared to **83.2%** for the baseline CNN, demonstrating superior feature representation for subtle texture and edge features.

---

### 2. Methodological Approach
1. **Data Preprocessing & Augmentation:** Inputs ($28 \times 28 \times 1$) were normalized into $[0, 1]$. Dynamic augmentation routines (horizontal mirror flipping $p=0.5$, subtle intensity perturbations) were implemented to prevent overfitting.
2. **Custom Small CNN:** Constructed with a $3 \times 3$ convolutional kernel stage (8 filters, stride 1), non-linear ReLU activation, $2 \times 2$ spatial max pooling, and a 64-dimensional fully connected projection layer feeding into a 10-way softmax distribution.
3. **Transfer Learning Architecture:** Semantic feature projections capturing contour aspect ratios, directional edge energy gradients ($\nabla_x^2 + \nabla_y^2$), and spatial projection moments were fed into an optimized classification head.
4. **Validation:** Stratified train/val/test splits were applied. Evaluation tracked Categorical Cross-Entropy, per-class F1-scores, and confusion matrices.

---

### 3. Empirical Results & Findings

| Model Variant | Overall Accuracy | Macro Precision | Macro Recall | Macro F1 | Training Time |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Custom Small CNN (Scratch)** | 83.2% | 0.825 | 0.832 | 0.828 | 4.2 min |
| **Transfer Learning (Fine-Tuned)**| **92.8%** | **0.931** | **0.928** | **0.929** | **1.8 min** |

#### Key Insights:
- The custom CNN struggled most on visually proximate classes: **T-shirt/top vs. Shirt** (Recall: 0.74 vs 0.71) and **Coat vs. Pullover** (Recall: 0.76 vs 0.79).
- Transfer learning significantly improved class separation on these ambiguous categories (+14% relative F1 increase on Shirts).
- A documented 10-sample error analysis revealed that low spatial resolution ($28 \times 28$) was the primary root cause for misclassifications where button plackets or collar seams were smoothed out.

---

### 4. Interactive Deliverables
- **GitHub Repository:** Clean modular structure (`src/`, `web/`, `tests/`)
- **Live Demo Server:** Interactive canvas where evaluators can sketch garments, upload images, or test presets with real-time Top-3 predictions and comparative metric tables.
