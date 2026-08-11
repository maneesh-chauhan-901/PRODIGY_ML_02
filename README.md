# Customer Segmentation Using K-Means Clustering

Simple demo project that groups retail store customers into segments using K-Means clustering.

## Files

- `app.py` - Streamlit application (main code)
- `Mall_Customers.csv` - Dataset (place this file in the project root)
- `requirements.txt` - Python dependencies

## Run locally

1. Create a virtual environment and activate it.

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Windows (cmd):

```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open the URL shown by Streamlit in your browser.

## Notes

- The app uses `Annual Income (k$)` and `Spending Score (1-100)` for clustering.
- Use the Elbow Method to choose cluster count, then view segmentation and predict for new customers.
