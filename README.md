<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Career Switch Prediction — README</title>
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <style>
    body { font-family: -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial; line-height:1.45; color:#111; padding:24px; max-width:900px; }
    h1 { margin-bottom:6px; }
    p.lead { color:#333; margin-top:0; }
    pre { background:#f6f8fa; padding:12px; border-radius:6px; overflow:auto; }
    ul { margin-top:6px; }
    .small { font-size:0.95rem; color:#555; }
    .tag { display:inline-block; background:#eef6ff; color:#0366d6; padding:4px 8px;border-radius:6px;margin-right:6px;font-size:0.85rem; }
  </style>
</head>
<body>
  <h1>Career Switch Prediction</h1>
  <p class="lead">Short project README — predicts whether an individual will change career using multiple models (Neural Network, Logistic Regression, KNN).</p>

  <p class="small">
    <span class="tag">Dataset:</span> <code>Career_Switch_Prediction_Dataset.csv</code>
    &nbsp; <span class="tag">Target:</span> <code>will_change_career</code>
  </p>

  <h2>What this repo contains</h2>
  <ul>
    <li>Data preprocessing & encoding (LabelEncoder, OneHotEncoder)</li>
    <li>EDA: histograms, boxplots, correlation heatmaps</li>
    <li>Models: <strong>MLPClassifier (Neural Network)</strong>, Logistic Regression, KNN</li>
    <li>Evaluation: accuracy, precision/recall/F1, ROC/AUC, confusion matrices</li>
  </ul>
</body>
</html>
