import math
import pickle

import pandas as pd
from flask import Flask, render_template_string, request
from sklearn.linear_model import Ridge, RidgeCV

app = Flask(__name__)

# Only load pickle files that you trust.
with open("Ridge.pkl", "rb") as f:
    model = pickle.load(f)

if not isinstance(model, (Ridge, RidgeCV)):
    raise SystemExit(f"Ridge.pkl holds a {type(model).__name__}, not a Ridge model.")

names = getattr(model, "feature_names_in_", None)
FEATURES = list(names) if names is not None else [f"Feature {i + 1}" for i in range(model.n_features_in_)]

PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ridge Predictor</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{min-height:100vh;display:flex;align-items:center;justify-content:center;padding:24px;font-family:system-ui,sans-serif;color:#fff;
background:linear-gradient(-45deg,#0f0c29,#302b63,#1b4965,#6a1b6e);background-size:400% 400%;animation:bg 12s ease infinite}
@keyframes bg{50%{background-position:100% 50%}}
.card{width:100%;max-width:440px;padding:32px;border-radius:24px;background:rgba(255,255,255,.1);backdrop-filter:blur(16px);box-shadow:0 20px 60px rgba(0,0,0,.4);animation:rise .8s ease both}
@keyframes rise{from{opacity:0;transform:translateY(40px)}}
h1{text-align:center;margin-bottom:20px}
label{display:block;margin:14px 0 6px;font-weight:600}
input{width:100%;padding:12px;border-radius:12px;border:1px solid #ffffff44;background:#0004;color:#fff;font-size:1rem;outline:none;transition:.3s}
input:focus{border-color:#00d4ff;box-shadow:0 0 16px #00d4ff99}
button{width:100%;margin-top:24px;padding:14px;border:0;border-radius:14px;color:#fff;font-size:1.1rem;font-weight:700;cursor:pointer;background:linear-gradient(90deg,#ff4d8d,#8a5cff,#00b4d8);transition:.3s}
button:hover{transform:scale(1.03);box-shadow:0 10px 30px #8a5cff99}
.result{margin-top:22px;padding:18px;border-radius:14px;text-align:center;background:#2ee59d33;border:1px solid #2ee59d;animation:pop .7s cubic-bezier(.2,1.6,.4,1) both}
.error{background:#ff5c7a33;border-color:#ff5c7a}
@keyframes pop{from{opacity:0;transform:scale(.5)}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
</head>
<body>
<main class="card">
  <h1>✨ Ridge Predictor</h1>
  <form method="post">
    {% for name in features %}
    <label for="f{{ loop.index0 }}">{{ name }}</label>
    <input type="number" step="any" id="f{{ loop.index0 }}" name="f{{ loop.index0 }}" value="{{ form.get('f' ~ loop.index0, '') }}" required>
    {% endfor %}
    <button type="submit">Predict</button>
  </form>
  {% if result is not none %}<div class="result">Prediction<h2>{{ result }}</h2></div>{% endif %}
  {% if error %}<div class="result error">{{ error }}</div>{% endif %}
</main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            values = [float(request.form[f"f{i}"]) for i in range(len(FEATURES))]
            if not all(map(math.isfinite, values)):
                raise ValueError
            X = pd.DataFrame([values], columns=FEATURES) if names is not None else [values]
            result = f"{model.predict(X).ravel()[0]:.4f}"
        except (KeyError, ValueError):
            error = "Please enter a valid number in every field."
    return render_template_string(PAGE, features=FEATURES, form=request.form, result=result, error=error)


if __name__ == "__main__":
    app.run()
