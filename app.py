import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

# Only load pickle files that you trust: loading one can run code.
with open(Path(__file__).parent / "Ridge.pkl", "rb") as f:
    model = pickle.load(f)

PAGE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Diabetes Risk Predictor</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{min-height:100vh;font-family:"Segoe UI",system-ui,sans-serif;color:#fff;display:flex;justify-content:center;align-items:center;padding:32px 16px;overflow-x:hidden;
  background:linear-gradient(-45deg,#0f0c29,#302b63,#1b4965,#24243e);background-size:400% 400%;animation:bg 14s ease infinite}
@keyframes bg{0%,100%{background-position:0 50%}50%{background-position:100% 50%}}
.blob{position:fixed;border-radius:50%;filter:blur(60px);opacity:.45;z-index:-1;animation:float 9s ease-in-out infinite alternate}
.b1{width:320px;height:320px;background:#ff4d8d;top:-80px;left:-60px}
.b2{width:380px;height:380px;background:#00d4ff;bottom:-120px;right:-80px;animation-delay:-4s}
.b3{width:220px;height:220px;background:#8a5cff;top:45%;left:65%;animation-delay:-7s}
@keyframes float{to{transform:translate(70px,50px) scale(1.2)}}
.card{width:100%;max-width:760px;padding:36px;border-radius:24px;background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.18);backdrop-filter:blur(18px);box-shadow:0 25px 60px rgba(0,0,0,.4);animation:rise .8s ease both}
@keyframes rise{from{opacity:0;transform:translateY(40px)}}
h1{text-align:center;font-size:clamp(1.6rem,5vw,2.4rem);background:linear-gradient(90deg,#00d4ff,#ff7eb3,#00d4ff);background-size:200%;-webkit-background-clip:text;background-clip:text;color:transparent;animation:shine 4s linear infinite}
@keyframes shine{to{background-position:200%}}
.sub{text-align:center;opacity:.75;margin-top:4px}
.ecg{display:block;width:100%;height:60px;margin:10px 0 18px}
.ecg path{fill:none;stroke:#ff7eb3;stroke-width:2.5;stroke-dasharray:1000;animation:beat 3s linear infinite}
@keyframes beat{from{stroke-dashoffset:1000}to{stroke-dashoffset:-1000}}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:18px}
.field{animation:rise .6s ease both}
label{display:block;font-weight:600;margin-bottom:6px}
small{display:block;opacity:.6;font-weight:400}
input{width:100%;padding:12px 14px;border-radius:12px;border:1px solid rgba(255,255,255,.25);background:rgba(0,0,0,.25);color:#fff;font-size:1rem;outline:none;transition:.3s}
input:focus{border-color:#00d4ff;box-shadow:0 0 16px rgba(0,212,255,.6);transform:translateY(-2px)}
button{width:100%;margin-top:26px;padding:15px;border:0;border-radius:14px;font-size:1.1rem;font-weight:700;color:#fff;cursor:pointer;background:linear-gradient(90deg,#ff4d8d,#8a5cff,#00b4d8);background-size:200%;transition:.4s}
button:hover{background-position:100%;transform:scale(1.02);box-shadow:0 10px 30px rgba(138,92,255,.6)}
button:disabled{cursor:wait;opacity:.8}
.spin{display:inline-block;width:18px;height:18px;margin-right:8px;vertical-align:-3px;border:3px solid rgba(255,255,255,.4);border-top-color:#fff;border-radius:50%;animation:rot .8s linear infinite}
@keyframes rot{to{transform:rotate(360deg)}}
#result{display:none;margin-top:24px;padding:22px;border-radius:16px;text-align:center}
#result.show{display:block;animation:pop .6s cubic-bezier(.2,1.6,.4,1) both}
@keyframes pop{from{opacity:0;transform:scale(.6)}}
#result .icon{font-size:3rem;animation:pulse 1.4s ease-in-out infinite}
@keyframes pulse{50%{transform:scale(1.18)}}
.low{background:rgba(0,200,120,.22);border:1px solid #2ee59d}
.high{background:rgba(255,60,90,.22);border:1px solid #ff5c7a}
.err{background:rgba(255,180,0,.2);border:1px solid #ffc247}
.note{text-align:center;font-size:.8rem;opacity:.6;margin-top:18px}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
</head>
<body>
<div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div>
<main class="card">
  <h1>Diabetes Risk Predictor</h1>
  <p class="sub">Enter the health details below</p>
  <svg class="ecg" viewBox="0 0 700 60" preserveAspectRatio="none" aria-hidden="true">
    <path d="M0 30H180l15-10 15 10h30l12 20 16-45 16 40 12-15h60l20-12 20 12H700"/>
  </svg>
  <form id="form">
    <div class="grid">
      {% for name, label, hint, low, high, step in fields %}
      <div class="field" style="animation-delay: {{ loop.index0 * 0.08 }}s">
        <label for="{{ name }}">{{ label }}<small>{{ hint }}</small></label>
        <input type="number" id="{{ name }}" name="{{ name }}" min="{{ low }}" max="{{ high }}" step="{{ step }}" required>
      </div>
      {% endfor %}
    </div>
    <button id="btn" type="submit">Predict</button>
  </form>
  <div id="result" role="status"></div>
  <p class="note">For learning purposes only. This is not a medical diagnosis; please consult a doctor.</p>
</main>
<script>
const form = document.getElementById("form"), btn = document.getElementById("btn"), box = document.getElementById("result");
function show(cls, icon, title, text) {
  box.className = ""; void box.offsetWidth;  // restart the animation
  box.className = "show " + cls;
  box.innerHTML = '<div class="icon"></div><h2></h2><p></p>';
  box.children[0].textContent = icon;
  box.children[1].textContent = title;
  box.children[2].textContent = text;
  box.scrollIntoView({behavior: "smooth", block: "nearest"});
}
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  btn.disabled = true;
  btn.innerHTML = '<span class="spin"></span>Analysing...';
  box.className = "";
  try {
    const res = await fetch("/predict", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(Object.fromEntries(new FormData(form)))});
    const data = await res.json();
    if (!res.ok) show("err", "⚠️", "Check your input", data.error);
    else if (data.prediction === 1) show("high", "❗", "Higher risk of diabetes", "Please consider getting tested by a doctor.");
    else show("low", "✅", "Lower risk of diabetes", "The model did not flag these values.");
  } catch {
    show("err", "⚠️", "Something went wrong", "Could not reach the server.");
  }
  btn.disabled = false;
  btn.textContent = "Predict";
});
form.addEventListener("input", () => box.className = "");
</script>
</body>
</html>
"""

# name, label, hint, min, max, step (names and order match the model)
FIELDS = [
    ("Pregnancies", "Pregnancies", "Number of times", 0, 20, 1),
    ("Glucose", "Glucose", "mg/dL, 2-hour test", 0, 300, 1),
    ("BloodPressure", "Blood Pressure", "Diastolic, mm Hg", 0, 200, 1),
    ("SkinThickness", "Skin Thickness", "Triceps fold, mm", 0, 100, 1),
    ("Insulin", "Insulin", "2-hour serum, mu U/ml", 0, 900, 1),
    ("BMI", "BMI", "kg/m²", 0, 80, 0.1),
    ("DiabetesPedigreeFunction", "Pedigree Function", "Family history score", 0, 3, 0.001),
    ("Age", "Age", "Years", 1, 120, 1),
]


@app.route("/")
def home():
    return render_template_string(PAGE, fields=FIELDS)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send the values as a JSON object."), 400

    values = {}
    for name, label, _, low, high, _ in FIELDS:
        try:
            value = float(data[name])
        except (KeyError, TypeError, ValueError):
            return jsonify(error=f"Please enter a number for {label}."), 400
        if not low <= value <= high:  # also rejects NaN
            return jsonify(error=f"{label} must be between {low} and {high}."), 400
        values[name] = value

    result = int(model.predict(pd.DataFrame([values]))[0])
    return jsonify(prediction=result)


if __name__ == "__main__":
    app.run(debug=False)
