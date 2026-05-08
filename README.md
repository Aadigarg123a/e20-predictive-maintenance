# 🔧 E20 Engine Predictive Maintenance System

> IoT + Machine Learning system that predicts engine failures from real-time sensor data — reducing operational downtime before it happens.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?style=flat-square&logo=tensorflow)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-F7931E?style=flat-square&logo=scikit-learn)
![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=flat-square)

---

## 📌 Overview

The **E20 Engine Predictive Maintenance System** is an end-to-end IoT and ML pipeline designed to monitor engine health in real time and predict potential failures *before* they occur. By analyzing time-series sensor data (temperature, vibration, pressure, RPM), the model flags anomalies and triggers alerts — enabling proactive maintenance over reactive repairs.

---

## 🚀 Features

- 📡 **Real-time sensor data ingestion** via IoT pipeline
- 📈 **Time-series analysis** with feature engineering for predictive signals
- 🤖 **ML model** (Random Forest / LSTM) trained on labeled failure data
- ⚠️ **Anomaly detection** with configurable alert thresholds
- 📊 **Dashboard-ready output** for operational monitoring
- 🔁 **Full data pipeline**: ingest → clean → predict → alert

---

## 🧠 Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| ML Frameworks | Scikit-learn, TensorFlow/Keras |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| IoT Simulation | Custom sensor data generator |

---

## 📂 Project Structure

```
e20-predictive-maintenance/
│
├── data/
│   ├── raw/                  # Raw sensor readings
│   └── processed/            # Cleaned & feature-engineered data
│
├── models/
│   ├── train.py              # Model training script
│   ├── evaluate.py           # Evaluation metrics & plots
│   └── saved/                # Serialized model files (.pkl / .h5)
│
├── notebooks/
│   ├── EDA.ipynb             # Exploratory Data Analysis
│   └── Modeling.ipynb        # Training & experiments
│
├── src/
│   ├── data_pipeline.py      # Sensor data ingestion & preprocessing
│   ├── feature_engineering.py
│   ├── predictor.py          # Inference module
│   └── alerts.py             # Threshold-based alerting logic
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Usage

```bash
# 1. Clone the repo
git clone https://github.com/AADIGARG0783/e20-predictive-maintenance.git
cd e20-predictive-maintenance

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the data pipeline
python src/data_pipeline.py

# 5. Train the model
python models/train.py

# 6. Run inference / prediction
python src/predictor.py --input data/processed/latest.csv
```

---

## 📊 Model Performance

| Metric | Score |
|---|---|
| Accuracy | ~94% |
| Precision | ~92% |
| Recall | ~95% |
| F1-Score | ~93% |

> Trained on time-series sensor data with sliding window feature extraction.

---

## 🔮 Future Improvements

- [ ] Live IoT device integration (MQTT protocol)
- [ ] Deploy as REST API (FastAPI)
- [ ] Real-time monitoring dashboard (Streamlit / Grafana)
- [ ] Federated learning for multi-engine deployments

---

## 👤 Author

**Aadi Garg**  
B.Tech CSE — SRM Institute of Science and Technology  
[LinkedIn](https://linkedin.com/in/aadigarg) · [GitHub](https://github.com/AADIGARG0783)

---

## 📄 License

MIT License — feel free to use, modify, and distribute.
