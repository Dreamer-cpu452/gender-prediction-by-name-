from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("gender_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():

    name = request.form['name']

    data = vectorizer.transform([name])

    prediction = model.predict(data)[0]

    return render_template(
        "result.html",
        name=name,
        prediction=prediction
    )

if __name__ == '__main__':
    app.run(debug=True)