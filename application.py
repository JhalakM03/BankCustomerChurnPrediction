from flask import Flask, render_template, request
import pandas as pd

from src.pipelines.prediction_pipleine import PredictionPipeline
import sys

print("Python running from:", sys.executable)
app=Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predit_form", methods=["GET","POST"])

def predict_form():
    if request.method=="GET":
        return render_template("form.html")
    try:
        data=request.form
        df=pd.DataFrame([data.to_dict()])

        numeric_cols = [
            "age",
            "tenure",
            "monthlycharges",
            "totalcharges",
            "annual_income",
            "credit_score"
        ]
        for col in numeric_cols:
            df[col]=pd.to_numeric(df[col])

        pipeline=PredictionPipeline()
        prediction=pipeline.predict(df)

        result=(
            "Customer Likely To Churn"
            if int(prediction[0]) == 1
            else "Customer Likely To Stay"
        )

        return render_template("form.html", result=result)
    

    except Exception as e:
        raise f"Error: {str(e)}"
    

if __name__=="__main__":
    app.run(host="0.0.0.0",port=5000,debug=True)