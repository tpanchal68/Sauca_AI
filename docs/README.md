# Śauca.AI (शौच)
> **Pure Data. Proven Insights.**

* Status: MVP Candidate (v0.1.0-alpha)
* Initial release focused on establishing the core end-to-end data lifecycle.
---

## 💎 Core Value Proposition
Śauca.AI is a professional-grade internal analytics platform designed to bridge the "Access Gap" for enterprise data science. By centralizing fragmented "Shadow IT" workflows into a governed, modular ecosystem, it transforms local scripts into permanent corporate assets.

* Modular Integrity: Built on a strict src directory standard to ensure codebase scalability and environment purity.
* Iterative Purification: Features the DataPipe engine, allowing users to perform non-destructive, multi-round data cleansing.
* Governed ML Lifecycle: Centralizes model building, leaderboard comparisons, and production releases in a single governed interface.

---

## 🛠 Technical Specifications
To ensure stability and reproducibility within the user environment, this project is pinned to specific environment standards.

*   **Tested Python Version:** `3.12.10`
*   **Primary Architecture:** Modular `src` directory structure (replacing standard `/app` patterns).
*   **Core Stack:** Flask (Backend), Bootstrap 5 (UI), and Bokeh/jQuery (Visualization).

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you are using the verified Python version:
```bash
python --version  # Should return 3.12.10
```

### 2. Installation
Due to a version conflict where TensorFlow requires numpy < 2 and SHAP requires numpy >= 2, you must follow this exact installation sequence to ensure environment stability.

1. Install core dependencies:
```bash
pip install -r requirements.txt
```

2. Install SHAP:
```bash
pip install shap
```

3. **Resolve Dependency Conflict (Force Downgrade):**
Install the tested version of NumPy to satisfy TensorFlow requirements:
```bash
pip install numpy==1.26.4
```

### 3. Running the Platform
From the root directory, execute the application:
```bash
python run.py
```

---

## 📂 Project Structure
Following professional "Inner-Source" standards, the logic is decoupled into a modular `src` folder:

*   **`src/`**: The core application logic.
*   **`src/templates/`**: UI components including the Philosophy (About) and Legal/License pages.
*   **`src/static/`**: Custom CSS, JavaScript, and asset files.
*   **`data/`**: Local sandboxed environment for initial ETL testing.

---

## 🚀 Core Features
*   **Modular Transformation Pipeline**: Multi-round data cleansing and aggregation within a dedicated `src` directory structure.
*   **Intelligent Data Analysis**: Built-in `DataAnalysisSuggester` to automatically identify outliers and missing values.
*   **Production Model Registry**: Manage model lifecycles, from hyperparameter tuning to "Champion" promotion.
*   **Interactive Dashboards**: Dynamic visualization using Bokeh with automated parameter extraction based on data types.

---

## 🛠️ Tech Stack
- **Languages**: Python, SQL.
- **Frameworks**: Flask, Scikit-learn, TensorFlow, XGBoost, Bokeh.
- **Infrastructure**: Docker, Kubernetes, OpenTelemetry (OTLP).

---

## ⚖️ Legal & Governance
This project is released under the **MIT License**. 

**Disclaimer:** Śauca.AI is provided "AS IS." Users are responsible for data integrity and the interpretation of insights. For full legal terms, navigate to the **Legal & License** tab within the application UI.

---
**Developed by:** Tejash Panchal  
**Environment:** User Development  
© 2026
