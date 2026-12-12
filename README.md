# Automotive Extended Target Tracking and Vulnerable Road User Classification Using Radar Micro-Doppler and Camera Fusion


[![Python](https://img.shields.io/badge/Python-3.8%2B-green.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](#license)

A simulation-based research framework for **Advanced Driver Assistance Systems (ADAS)** focusing on automotive target state estimation, extended object tracking, and Vulnerable Road User (VRU) classification using 77 GHz radar measurements, micro-Doppler signatures, and machine learning.

---

## 📌 Overview

Reliable environmental perception in autonomous and semi-autonomous driving requires accurate kinematic state estimation and road-user classification under noisy sensor observations and ego-vehicle motion. This repository implements and evaluates:

1. **State Estimation & Statistical Benchmarking:**
   * **Baseline Linear Kalman Filter (KF):** Constant-velocity 2D tracking using noisy Cartesian (simulated GPS) measurements.
   * **Pseudo-Linear Kalman Filter (PLKF):** Non-linear polar range and bearing ($r, \theta$) tracking from a moving radar platform with dynamic **ego-motion compensation** and first-order Taylor series Jacobian linearization.
   * **Monte Carlo & PCRLB Validation:** A 1,000-run Monte Carlo simulation framework validating estimator optimality and statistical efficiency against the analytical **Posterior Cramér-Rao Lower Bound (PCRLB)**.

2. **Extended Object Tracking & Micro-Doppler Modeling:**
   * **77 GHz Radar Simulation:** Models multi-point reflection geometries (e.g., L-shaped surfaces for large vehicles) and spatial Doppler spreads across targets.
   * **Extended-Object Kalman Filter (EOKF):** Jointly tracks target centroids, velocities, and physical dimensions (length and width) using exponential bounding-box smoothing.
   * **Micro-Doppler Signatures:** Simulates time-varying radial velocity modulations induced by swinging limbs (pedestrians) and rotating wheels (cyclists).

3. **Road-User Classification:**
   * **RBF-Kernel Support Vector Machine (SVM):** Classifies 5 distinct road-user categories (**Bus, Car, Cyclist, Pedestrian, and Static Object**) using raw and engineered geometric/kinematic features.
   * **Leakage-Free Validation:** Tuned via 5-fold stratified group cross-validation (grouped by physical target ID) and evaluated across unseen random-seed simulations.

---

## 🏗️ System Architecture & Pipeline

```text
[1. Vehicle & Radar Simulation] 
       │
       ├──► Cartesian GPS Measurements ──► [2. Baseline Linear KF] ──► Trajectory & Innovation Analysis
       │
       └──► Polar Radar + Ego-Motion ────► [3. PLKF (Jacobian)] ───► 1,000-Run Monte Carlo vs. PCRLB
                                                    │
       ┌────────────────────────────────────────────┘
       ▼
[4. 77 GHz Multi-Point & Micro-Doppler Model]
       │
       ├──► [5. Extended-Object KF (EOKF)] ──► Centroid & Bounding Box (L × W) Estimation
       │
       └──► [6. Feature Engineering (10D)] ──► [7. RBF-SVM Classifier] ──► Multi-Class VRU Detection
```

---

## 📊 Key Results & Performance

### 1. Target Tracking & PCRLB Benchmarking (1,000 Monte Carlo Runs)
The Pseudo-Linear Kalman Filter accurately compensates for platform ego-motion ($v_{x,\text{ego}} = 15.0\text{ m/s}, v_{y,\text{ego}} = 8.0\text{ m/s}$) and closely tracks the theoretical Posterior Cramér-Rao Lower Bound:

| State Component | Steady-State 1,000-Run RMSE | Theoretical PCRLB Limit | Notes |
| :--- | :---: | :---: | :--- |
| **X Position** | `0.5828 m` | `0.4138 m` | Stable convergence with minimal optimality gap |
| **Y Position** | `0.4926 m` | `0.3894 m` | Accurate under non-linear polar noise |
| **$V_x$ Velocity** | `0.0151 m/s` | `0.0091 m/s` | Rapid decay; high velocity observability |
| **$V_y$ Velocity** | `0.0118 m/s` | `0.0084 m/s` | Tight alignment with theoretical bound |

### 2. Extended-Object Tracking (77 GHz Radar)
* **Bus ($12.0\text{ m} \times 3.0\text{ m}$):** Modeled with 6 L-shaped reflection points; exhibits a $\sim 154\text{ Hz}$ Doppler spread ($4955\text{ Hz}$ to $5109\text{ Hz}$) due to azimuth variation across its body. EOKF accurately recovers both centroid and bounding extent.
* **Car ($4.5\text{ m} \times 1.8\text{ m}$), Cyclist ($1.8\text{ m} \times 0.6\text{ m}$), Pedestrian ($0.6\text{ m} \times 0.6\text{ m}$):** Successfully tracked over 25–50 frames ($\Delta t = 0.1\text{ s}$).

### 3. Road-User Classification (RBF-SVM)
Trained on 150 physical targets (2,845 detections) using a 10-dimensional feature space ($l, w, v, v_D, A, a, |v|, |v_D|, \Delta_{vD}, \ln(1+A)$) with optimal hyperparameters $C = 100, \gamma = 0.01$:

| Evaluation Protocol | Accuracy | Balanced Accuracy | Macro F1-Score |
| :--- | :---: | :---: | :---: |
| **5-Fold Stratified Group CV** | $0.921 \pm 0.030$ | $0.920 \pm 0.030$ | $0.913 \pm 0.037$ |
| **Unseen Simulation (Detection-Level)** | $0.886$ | $0.885$ | $0.885$ |
| **Unseen Simulation (Target-Level Voting)** | $0.889$ | — | — |
| **5 Additional Unseen Seeds (Mean)** | $0.939 \pm 0.022$ | — | $0.938 \pm 0.022$ |

* **Per-Class Highlights (Unseen Simulation):** `Bus` ($F_1 = 1.00$) and `Car` ($F_1 = 0.99$) achieve near-perfect separation, while `Cyclist` ($F_1 = 0.87$) and `Pedestrian` ($F_1 = 0.82$) show strong recall ($0.96$ for pedestrians), with minor confusion between small/slow `Static Objects` and `Pedestrians`.

---

## 🛠️ Tech Stack & Dependencies

* **Language:** Python 3.8+
* **Scientific Computing:** `NumPy`, `SciPy`
* **Machine Learning:** `scikit-learn` (SVC, StandardScaler, SimpleImputer, StratifiedGroupKFold, GridSearchCV)
* **Data Handling & Visualization:** `Pandas`, `Matplotlib`, `Seaborn`

### Installation
```bash
git clone https://github.com/your-username/automotive-radar-vru-tracking.git
cd automotive-radar-vru-tracking
pip install numpy scipy pandas scikit-learn matplotlib seaborn
```

---

## 🚀 Usage

*(Update script filenames below to match your exact repository layout)*

1. **Run Baseline KF, PLKF Ego-Motion & 1,000-Run PCRLB Monte Carlo Simulation:**
   ```bash
   python src/tracking_pcrlb_simulation.py
   ```
2. **Run 77 GHz Extended-Object Tracking & Micro-Doppler Profile Generation:**
   ```bash
   python src/extended_object_microdoppler.py
   ```
3. **Train & Evaluate the RBF-SVM Road-User Classifier:**
   ```bash
   python src/vru_svm_classification.py
   ```

---

## 🔮 Future Scope

* **Micro-Doppler Feature Integration:** Incorporating time-frequency spectrogram features (e.g., Doppler bandwidth, limb/wheel modulation frequencies) directly into the classifier to eliminate ambiguity between stationary clutter and slow-moving pedestrians.
* **Multimodal Sensor Fusion:** Fusing 77 GHz radar detections with RGB camera object detectors (e.g., YOLO/Mask R-CNN) and LiDAR point clouds to improve classification under occlusion and adverse weather.
* **Real-World Dataset Validation:** Benchmarking the tracking and classification pipeline on public automotive radar datasets (e.g., nuScenes, RadarScenes, or RADIATE).

---

## 👥 Authors & Supervision

* **Swastika Das**  — M.Sc. Data Science, NIT Arunachal Pradesh
* **Swati Patel**  — M.Sc. Data Science, NIT Arunachal Pradesh
* **Supervisor:** **Dr. Anirban Roy**, Professor of Practice, Wadhwani School of AI & Intelligent Systems (WSAIS), **Indian Institute of Technology, Kanpur**

---

## 📚 Key References

1. V. J. Aidala and S. E. Hammel, *"Utilization of modified polar coordinates for bearings-only tracking,"* IEEE Trans. Automatic Control, 1983.
2. D. Kellner et al., *"Instantaneous ego-motion estimation using Doppler radar,"* IEEE Intelligent Vehicles Symposium (IV), 2013.
3. P. Tichavský et al., *"Posterior Cramér-Rao bounds for tracking a random target using measurements of bearing only,"* IEEE Trans. Signal Processing, 1998.
4. S. Yao et al., *"Radar-Camera Fusion for Object Detection and Semantic Segmentation in Autonomous Driving: A Comprehensive Review,"* IEEE Trans. Intelligent Vehicles, 2024.
