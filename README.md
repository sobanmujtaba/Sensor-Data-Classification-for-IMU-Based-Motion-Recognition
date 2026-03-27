# Sensor-Synth: MPU6050 Motion Classification

A high-performance Python machine learning pipeline designed to classify human motion patterns using **MPU6050 accelerometer data**. This project transforms raw tri-axial sensor telemetry into actionable insights using advanced feature engineering and optimized classifiers.

##  Key Features

  * **Signal Intelligence:** Automated data preprocessing, smoothing, and noise reduction.
  * **Dual-Domain Feature Extraction:** Extracts 20+ features across both Time and Frequency domains (FFT-based).
  * **Optimized Classifiers:** Includes a Hyperparameter-tuned **SVM** and a **Random Forest** with built-in feature importance analysis.
  * **Cyberpunk Visuals:** High-contrast, dark-themed visualizations designed for modern terminal aesthetics and Obsidian-style documentation.

-----

##  Project Architecture

```text
.
├── data/                       # Dataset storage
│   └── LAICA_HAR_DATASET.csv   # Raw MPU6050 telemetry
├── plots/                      # Generated visual insights
│   ├── confusion_matrix.png    # Model performance heatmaps
│   ├── eda_correlation.png     # Feature relationship mapping
│   ├── eda_distribution.png    # Sensor signal density
│   └── rf_feature_importance.png
├── main.py                     # Primary execution pipeline
└── requirements.txt            # Dependency manifest
```

-----

## Installation & Setup

1.  **Clone the Repository**

    ```bash
    git clone https://github.com/sobanmujtaba/Sensor-Data-Classification-for-IMU-Based-Motion-Recognition.git
    cd Sensor-Data-Classification-for-IMU-Based-Motion-Recognition
    ```

2.  **Initialize Environment**

    ```bash
    python -m venv .venv
    # Activate for Linux/macOS:
    source .venv/bin/activate
    # Activate for Windows:
    .venv\Scripts\activate
    ```

3.  **Install Dependencies**

    ```bash
    pip install -r requirements.txt
    ```

-----

## Usage

1.  Place your dataset in the `data/` folder (ensure it is named `LAICA_HAR_DATASET.csv`).
2.  Execute the pipeline:
    ```bash
    python main.py
    ```
3.  **Check the Output:**
      * **Console:** Real-time classification reports (Precision, Recall, F1-Score).
      * **`/plots`:** View the generated Cyberpunk-inspired analytical charts.

-----

## Feature Engineering Details

For every axis ($A_x, A_y, A_z$), the pipeline computes:

| Domain | Extracted Features |
| :--- | :--- |
| **Time Domain** | Mean, Std Dev, Max/Min, RMS, Skewness, Kurtosis |
| **Frequency Domain** | Dominant Frequency, Spectral Energy (via FFT) |

-----

## 📜 License

**MIT License**.

-----