# Human-in-the-Loop Intrusion Detection System (HITL-IDS)

MSc Cyber Security project (UFCE4B-60-M). Evaluates a Random Forest IDS on NSL-KDD,
confidence-based alert triage, simulated analyst feedback, and a Streamlit review dashboard
with a hash-chained decision log.

The analysts in the experiments are simulated. The dashboard walkthrough was a single-reviewer
functional check, not a user study. No human participants were recruited.

## Layout
- `Notebooks/01_EDA_NSL_KDD.ipynb` - preprocessing, models, KDDTest+ evaluation, triage, feedback experiments
- `Dashboard/app.py` - Streamlit dashboard
- `Dashboard/feedback_log_v2.csv` - decision log from the walkthrough (hash-chained)
- `Models/alerts_queue.csv`, `Models/alerts_features.csv` - the 200 alerts used by the dashboard
- `Models/simulation_results.csv`, `Models/heldout_family_results.csv` - raw experiment results

## Setup
Python 3.12.9, scikit-learn 1.9.0, pandas 3.0.3, NumPy 2.5.1, Streamlit 1.59.2.

    pip install -r requirements.txt

## Data
Download NSL-KDD (KDDTrain+.txt, KDDTest+.txt) and place them in `Dataset/NSL KDD/`.
The data are public and are not redistributed here.

## Run
1. Open the notebook and run all cells. The final cell trains the random forest and saves
   `Models/random_forest_ids.pkl` (not included: it only loads with the same scikit-learn version).
2. Start the dashboard from the `Dashboard` folder:

       python3 -m streamlit run app.py

3. Enter an Analyst ID in the sidebar. Use "Verify log integrity" to check the hash chain.

## Notes
The log is tamper-evident, not tamper-proof. The researcher view is a checkbox with no access control.