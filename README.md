# IPL 2027 Winner Predictor

A machine learning model that predicts the IPL 2027 champion, built on 1,234 matches (2008-2026), tested with walk-forward validation and 50,000 simulated seasons.

**Live dashboard:** https://ap24110011492.github.io/ipl-2027-winner-predictor/

## Result
- Predicted champion: Royal Challengers Bengaluru (13.7%)
- Predicted runner-up: Gujarat Titans (10.9%)
- Honest finding: pre-match accuracy is about 54% against 50% for a coin flip, so the title race is very open.

## How it works
1. Cleans ball-by-ball data and merges renamed teams
2. Builds pre-match features: team rating, form, head-to-head, venue, home ground, toss, player strength
3. Compares four models with walk-forward testing
4. Simulates 50,000 IPL seasons, including the playoffs
5. Backtests on 2023-2026

## Run it yourself
```
pip install pandas numpy scikit-learn
python ipl_2027_model.py IPL.csv results
```

## Data
Ball-by-ball IPL data, 2008-2026. Source: Kaggle (IPL dataset).
The raw data file is not included because of its size.

## Author
Donepudi Tanya
