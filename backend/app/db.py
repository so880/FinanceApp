import sqlite3
import pandas as pd
import yfinance as yf


def storage(companyCode, conn):
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS yfinance (
            Code TEXT,
            Date TEXT,
            Open REAL,
            High REAL,
            Low REAL,
            Close REAL,
            Volume INTEGER,
            PRIMARY KEY (Code, Date)
        )
        """
    )
    conn.commit()

    df = yf.download("{}.T".format(companyCode), period="10y", progress=False).sort_index()  # 10yは10年という意味

    # 列名が2段になっている場合は、1段目（Open, Close など）だけにする
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # 使う5列だけにして、空の値がある行を除く
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()

    rows = []
    for date, row in df.iterrows():
        rows.append(
            (
                companyCode,
                date.strftime("%Y-%m-%d"),
                float(row["Open"]),
                float(row["High"]),
                float(row["Low"]),
                float(row["Close"]),
                int(row["Volume"]),
            )
        )

    conn.executemany(
        "INSERT OR IGNORE INTO yfinance (Code, Date, Open, High, Low, Close, Volume) VALUES (?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()

    return df

