# Smartshelf
# Inventory Management & Demand Forecasting System

A comprehensive, data-driven system designed to forecast retail product demand, optimize inventory stock levels, and automate shelf space allocation. The project integrates an interactive **Streamlit dashboard** for business users with a high-performance **LightGBM machine learning pipeline** for data scientists and operational users.

---

## 🚀 Features

### 1. Interactive Streamlit Dashboard (`professional-inventory-system.py`)
*   **Data Ingestion**: Upload custom sales history (CSV or Excel) or generate simulated sales data directly in the app.
*   **Stock Alerts**: Real-time identification of **Critical** (below safety stock) and **Low** (below reorder point) stock items.
*   **Operational Optimization**:
    *   **Safety Stock**: Calculated using demand standard deviation and target service level.
    *   **Reorder Point (ROP)**: Predicts when to place replenishment orders based on daily demand and lead times.
    *   **Economic Order Quantity (EOQ)**: Calculates cost-optimal order sizes using annual demand, ordering cost, and holding cost.
*   **ABC Classification**: Automatically categories items (A: High Priority, B: Medium Priority, C: Low Priority) based on cumulative inventory value.
*   **Visual Analytics**: Charts showing top products, sales trends, and ABC value distributions.
*   **Actionable Purchase Orders**: Auto-generates shopping lists with order quantities and estimated costs, available for CSV download.

### 2. Machine Learning Demand Forecaster (LightGBM Pipeline)
*   **Feature Engineering (`features.py`)**: Extensively models time-series patterns, including:
    *   *Time features*: Month, Day of month, Day of year, Week of year, Day of week, Weekend flag.
    *   *Lag features*: Sales from 7, 30, 91, 98, 105, 112, 119, 126, 182, 364, 546, and 728 days prior.
    *   *Rolling window features*: Rolling means over 365, 546, and 730 days.
    *   *Exponentially Weighted Moving Average (EWM)*: Captures decay trend dynamics across multiple alpha values and lags.
*   **Train & Serve Pipeline (`train.py`, `serve.py`, `artifacts.py`)**:
    *   Trains a robust LightGBM regressor on historical data with automatic validation splitting and early stopping.
    *   Exposes a prediction serving API that reconstructs engineered features and outputs forecasted demand.
*   **CLI Prediction Tool (`prediction.py`)**: Allows users to input a target date and an optional store ID to retrieve top demand forecasts via terminal.

### 3. Shelf & Warehouse Optimizer (`prediction/`)
*   **Custom Dataset Pipeline (`prediction/demand_forcasting_model_training.py`)**: Prepares features, label encodes categorical dimensions (Country, Product), and trains a regression model on a country-product structured dataset.
*   **Operational Constraints Optimizer (`prediction/prediction (1).py`)**:
    *   Interactive command-line wizard asking for forecasting date, country, shelf capacity, and total warehouse capacity.
    *   **Shelf Allocation**: Allocates prime shelf space proportionally to forecasted demand for the top selling products.
    *   **7-Day Inventory Plan**: Calculates a 7-day suggested inventory stock (7-day forecast + 20% safety buffer) and warns if warehouse capacity is exceeded.

---

## 📁 Repository Structure

```directory
├── data/
│   ├── train.csv                # Historical sales data used for training the LightGBM model
│   └── test.csv                 # Testing/inference data
├── artifacts/
│   ├── lgb_model.txt            # Serialized LightGBM booster model
│   ├── cols.json                # Feature columns schema
│   ├── onehot.json              # One-hot encoding category vocabularies
│   └── feature_cfg.pkl          # Saved feature configuration dictionary
├── prediction/
│   ├── demand_forcasting_model_training.py  # Model trainer for country-product sales dataset
│   ├── prediction (1).py       # Interactive CLI shelf & inventory planner
│   ├── lgbm_demand_forecaster.pkl           # Saved pickled model for prediction subdirectory
│   ├── label_encoders.pkl                   # Saved label encoders (Country/Product)
│   └── historical_sales_for_lags.csv        # Historical sales cache for feature lagging
├── professional-inventory-system.py # Main Streamlit Dashboard Application
├── train.py                     # LightGBM pipeline training script
├── serve.py                     # LightGBM serving & inference API script
├── features.py                  # Time-series feature engineering utilities
├── artifacts.py                 # File I/O utilities for model artifacts
├── script.py                    # Indian retail synthetic sales data generator
├── annual_sample_sales.csv      # Generated sales data for Streamlit testing
```

---

## ⚙️ Setup & Installation

1.  **Clone or navigate** to the project workspace directory.
2.  **Install dependencies**:
    ```bash
    pip install streamlit pandas numpy lightgbm scikit-learn joblib
    ```
3.  **Generate sample data** (Optional - if you want to test with a pre-configured 1-year sales log of 51 Indian retail goods):
    ```bash
    python script.py
    ```

---

## 🚀 Running the Applications

### Option A: The Streamlit Web Dashboard (Recommended)
Launch the interactive dashboard to upload files, calculate stock optimization indexes, and visualize metrics:
```bash
streamlit run professional-inventory-system.py
```
Open the provided URL (usually `http://localhost:8501`) in your browser.

### Option B: Machine Learning Pipeline
To train the LightGBM model on your dataset and generate forecasts:
1.  **Train the model**:
    ```bash
    python train.py
    ```
    This script reads `data/train.csv`, runs feature engineering, trains a LightGBM model, saves artifacts in the `artifacts/` folder, and reports the validation SMAPE.
2.  **Inference via CLI**:
    ```bash
    python prediction.py
    ```
    Enter a YYYY-MM-DD date and store filter when prompted to view top high-demand products.

### Option C: Interactive Shelf & Warehouse Planner
To run shelf optimization and inventory constraints planning:
1.  **Train the country-product forecaster**:
    ```bash
    python prediction/demand_forcasting_model_training.py
    ```
2.  **Run the interactive CLI optimizer**:
    ```bash
    python "prediction/prediction (1).py"
    ```
    Enter the target date, select an available country, specify shelf capacity, and set inventory capacity to see space allocation suggestions and safety stock alerts.

---

## 📊 Core Formulations

*   **Safety Stock**: 
    $$\text{Safety Stock} = Z \times \text{StdDev(Demand)} \times \sqrt{\text{Lead Time}}$$
    *(where $Z$ is the service level multiplier, e.g., 1.65 for 95% service level)*
*   **Reorder Point (ROP)**:
    $$\text{ROP} = (\text{Average Daily Demand} \times \text{Lead Time}) + \text{Safety Stock}$$
*   **Economic Order Quantity (EOQ)**:
    $$\text{EOQ} = \sqrt{\frac{2 \times \text{Annual Demand} \times \text{Ordering Cost}}{\text{Holding Cost per Unit}}}$$
*   **ABC Classification**:
    *   **Class A**: Cumulative value top 0% – 70% (High control)
    *   **Class B**: Cumulative value 70% – 90% (Medium control)
    *   **Class C**: Cumulative value 90% – 100% (Low control)
