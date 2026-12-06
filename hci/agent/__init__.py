"""The Generative-UI agent: trained on the study data, run live on any web page.

  features.py   state (emotion window + page context) x candidate look -> feature vector (training == inference)
  dataset.py    data/<participant>/adaptations.csv + interactions.csv -> training examples with rewards
  model.py      fit / evaluate / save / load the look-scoring model (scikit-learn logistic regression)
  policy.py     when to adapt and which look to show: RulePolicy (study baseline) or LearnedPolicy (the model)
  generate.py   optional: an LLM writes the looks for content that has no pre-written versions
  runtime.py    webcam emotion stream + per-page state + decision log (same schema as the study)
  server.py     HTTP API + the drop-in script web/agent/genui-agent.js that adapts any page
  synthetic.py  fake participants with a known hidden preference, to test the pipeline before real data exists
"""
