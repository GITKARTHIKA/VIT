# Personalised Fraud Intelligence Dashboard

A Streamlit dashboard prototype for the personalised and adaptive financial fraud detection project.

## Run on Windows

1. Install Python 3.10 or newer.
2. Extract this ZIP file.
3. Open the extracted folder in VS Code.
4. Open the terminal in that folder and run:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

5. Open the local URL printed in the terminal (usually http://localhost:8501).

## Data modes

- **Illustrative demo:** creates clearly labelled synthetic example transactions so the dashboard layout can be explored.
- **Upload PaySim CSV:** upload the actual `paysim.csv` file. The dashboard checks expected columns and shows descriptive summaries.

## Important limitations

This is a dashboard prototype, not a completed or validated fraud detection model.
The displayed prototype risk score is a transparent illustrative heuristic based on amount-to-customer-median deviation and a simple frequency signal. It is not a trained model and must not be presented as measured fraud-detection performance.
The `isFraud` field is excluded from the prototype score and shown only as a ground-truth label for evaluation context.
PaySim does not contain GPS or device-location fields.
The network view currently displays account links as a table; graph-based detection needs to be implemented and validated separately.
