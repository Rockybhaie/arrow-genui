"""Offline analysis of the clean dataset (dataset/): feature tables, model comparison, figures.

  features.py   dataset/ -> three modelling tables (T1 look recommendation, T2 keep-or-undo, T3 implicit preference)
  models.py     the compared models (baselines, logistic regression, random forest, gradient boosting, MLP)
  compare.py    participant-grouped nested cross-validation, seeds, ablations, fusion, outputs to results/
  llm_judge.py  an LLM asked to pick the look (T1), as one more comparison row
"""
