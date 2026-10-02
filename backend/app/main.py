import json
import sqlite3
from flask import Flask

import db
import pipeline

app = Flask(__name__)

@app.route('http://localhost:5000/api/prediction/<int:companyCode>')
def prediction(companyCode):
    conn = sqlite3.connect("company_info.db")
    db.storage(companyCode, conn)

    conn.close()

if __name__ == '__main__':
    app.run(debug=True)