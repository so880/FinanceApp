import sqlite3
from flask import Flask, jsonify
from flask_cors import CORS

import db
import pipeline
import gemini_api

app = Flask(__name__)
CORS(app, origins=["http://localhost:5173", "http://127.0.0.1:5173"])

@app.route('/api/prediction/<int:companyCode>')
def prediction(companyCode):
    conn = sqlite3.connect("company_info.db")
    df = db.storage(companyCode, conn)
    news = gemini_api.Gemini_news(companyCode, conn)
    conn.close()

    # グラフは、特徴量を足す前の株価の表で作る
    chart = pipeline.make_chart(companyCode, df)

    df, today_df = pipeline.make_features(companyCode, df)
    df, X_train, y_train, X_test, y_test, std, mean = pipeline.split_data(companyCode, df)
    w, b = pipeline.train(X_train, y_train, lr=0.1, epochs=30000)

    # 正答率（%）
    p_test = pipeline.predict(X_test, w, b)
    pred = (p_test > 0.5).astype(int)
    accurancy = (pred == y_test).mean() * 100

    # 次の取引日に上がる確率（%）
    x_today = (today_df[pipeline.FEATURES].values - mean) / std
    probability = pipeline.predict(x_today, w, b)[0] * 100

    return jsonify({
        "accurancy": float(accurancy),
        "probability": float(probability),
        "chart": chart,
    })

if __name__ == '__main__':
    app.run(debug=True)