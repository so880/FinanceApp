import sqlite3
from flask import Flask, jsonify

import db
import pipeline

app = Flask(__name__)
CORS(app, origins=["http://localhost:5173", "http://127.0.0.1:5173"])

@app.route('http://localhost:5000/api/prediction/<int:companyCode>')
def prediction(companyCode):
    conn = sqlite3.connect("company_info.db")
    df = db.storage(companyCode, conn)
    df, today_df = pipeline.make_features(companyCode, df)
    df, X_train, y_train, X_test, y_test, std, mean = pipeline.split_data(companyCode, df)
    w, b = pipeline.train(X_train, y_train, lr=0.1, epochs=30000)

    accurancy = pipeline.predict(X_test, w, b) * 100
    today_df = (today_df - mean) / std
    probability = pipeline.predict(today_df, w, b)[0] * 100

    chart = pipeline.make_chart_svg(companyCode, df)

    conn.close()

    return jsonify({
        "accurancy": float(accurancy),
        "probability": float(probability),
        "chart": chart,
    })

if __name__ == '__main__':
    app.run(debug=True)