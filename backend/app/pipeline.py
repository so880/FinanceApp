import numpy as np
import pandas as pd
import plotly.graph_objects as go
import talib as ta

def make_features(companyCode, df):
    close, high, low, vol = df["Close"], df["High"], df["Low"], df["Volume"]

    df["ret1"] = close.pct_change() * 100
    df["ret5"] = close.pct_change(5) * 100
    df["dev5"] = (close - ta.SMA(close, 5)) / ta.SMA(close, 5) * 100
    df["dev25"] = (close - ta.SMA(close, 25)) / ta.SMA(close, 25) * 100
    df["rsi14"] = ta.RSI(close, timeperiod=14)
    macd, macdsig, hist = ta.MACD(close, 12, 26, 9)
    df["macd_hist"] = hist
    up2, mid, lo2 = ta.BBANDS(close, timeperiod=25, nbdevup=2, nbdevdn=2, matype=ta.MA_Type.SMA)
    df["bb_pos"] = (close - mid) / (up2 - mid)
    df["atr_rate"] = ta.ATR(high, low, close, timeperiod=14) / close * 100
    df["vol_rate"] = vol / vol.rolling(25).mean()

    # 明日の予測に使うものと学習検証に使うもので分ける
    df_sample = df
    df = df.iloc[:-1]
    today_df = df_sample.iloc[-1:]

    # 目的変数: 翌日上がったら1、そうでなければ0
    df["target"] = (close.pct_change().shift(-1) > 0).astype(int)

    df = df.dropna()
    today_df = today_df.dropna()

    return df, today_df

def split_data(companyCode, df):
    FEATURES = ["ret1", "ret5", "dev5", "dev25", "rsi14", "macd_hist", "bb_pos", "atr_rate", "vol_rate"]
    split = int(len(df) * 0.8) # 2:8という分け方をしている
    train, test = df.iloc[:split], df.iloc[split:]

    X_train_raw = train[FEATURES].values
    y_train = train["target"].values
    X_test_raw = test[FEATURES].values
    y_test = test["target"].values

    mean = X_train_raw.mean(axis=0)
    std = X_train_raw.std(axis=0)

    X_train = (X_train_raw - mean) / std
    X_test = (X_test_raw - mean) / std   # 検証データにも「学習データの」平均と標準偏差を使う

    return df, X_train, y_train, X_test, y_test, std, mean

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def predict(X, w, b):
    z = (np.dot(X, w)) + b # X:重み, w:特微量
    return sigmoid(z)

def loss(y, p):
    n = len(y)
    p = np.clip(p, np.exp(-15), 1 - np.exp(-15)) # 上限と下限をclipで設ける
    return -np.mean(y * np.log(p) + (1 - y)* np.log(1 - p)) # log(0)が定義できない

def train(X, y, lr, epochs): # epochs:学習回数, lr:学習移動幅
    w = np.zeros(X.shape[1])
    b = 0.0

    for i in range(epochs):
        p = predict(X, w, b)
        diff = p - y
        grad_w = (X.T @ diff) / len(y)
        grad_b = np.mean(diff)
        w = w - lr * grad_w
        b = b - lr * grad_b

    return w, b

def make_chart_svg(companyCode, df, days=100):
    df = df.copy()  # 渡された df を書き換えないように、写しを使う
    close = df["Close"]

    # 5日、25日移動平均の算出
    ma5, ma25 = ta.SMA(close, timeperiod=5), ta.SMA(close, timeperiod=25)
    df["ma5"], df["ma25"] = ma5, ma25

    ma5, ma25 = df["ma5"], df["ma25"]
    cross = ma5 > ma25

    cross_shift = cross.shift(1)
    temp_gc = (cross != cross_shift) & (cross == True)
    temp_dc = (cross != cross_shift) & (cross == False)

    # ゴールデンクロス発生日であればMA5の値、それ以外はNaN
    gc = [m if g == True else np.nan for g, m in zip(temp_gc, ma5)]

    # デッドクロス発生日であればMA25の値、それ以外はNaN
    dc = [m if d == True else np.nan for d, m in zip(temp_dc, ma25)]

    # データフレームのカラムとして保存
    df["gc"], df["dc"] = gc, dc

    # ボリンジャーバンドの算出
    upper2, _, lower2 = ta.BBANDS(close, timeperiod=25, nbdevup=2, nbdevdn=2, matype=0)
    df["upper2"], df["lower2"] = upper2, lower2

    # MACD、シグナル、ヒストグラムを算出
    macd, macdsignal, hist = ta.MACD(close, fastperiod=12, slowperiod=26, signalperiod=9)
    df["macd"] = macd
    df["macd_signal"] = macdsignal
    df["hist"] = hist

    # RSI
    rsi14 = ta.RSI(close, timeperiod=14)
    rsi28 = ta.RSI(close, timeperiod=28)
    df["rsi14"], df["rsi28"] = rsi14, rsi28

    # 補助線
    df["70"], df["30"] = [70 for _ in close], [30 for _ in close]

    # ストキャスティクス
    slowK, slowD = ta.STOCH(df["High"], df["Low"], df["Close"],
                            fastk_period=5, slowk_period=3, slowk_matype=0, slowd_period=3, slowd_matype=0)
    df["slowK"], df["slowD"] = slowK, slowD

    # 補助線
    df["80"], df["20"] = [80 for _ in close], [20 for _ in close]

    # 直近 days 営業日分だけを描く
    rdf = df.iloc[-days:].copy()

    rdf.index = pd.to_datetime(rdf.index).strftime("%m-%d-%Y")

    gc_df = rdf.loc[rdf["gc"].notna(), ["gc"]]
    dc_df = rdf.loc[rdf["dc"].notna(), ["dc"]]

    layout = {
        "height": 1000,
        "title": {"text": "{}".format(companyCode), "x": 0.5},
        "xaxis": {"rangeslider": {"visible": False}},
        "yaxis1": {"domain": [.46, 1.0], "title": "価格（円）", "side": "left", "tickformat": ","},
        "yaxis2": {"domain": [.40, .46]},
        "yaxis3": {"domain": [.30, .395], "title": "MACD", "side": "right"},  # MACD
        "yaxis4": {"domain": [.20, .295], "title": "RSI", "side": "right"},  # RSI
        "yaxis5": {"domain": [.10, .195], "title": "STC", "side": "right"},  # ストキャスティクス
        "yaxis6": {"domain": [.00, .095], "title": "Volume", "side": "right"},  # 出来高
        "plot_bgcolor": "light blue",
    }

    data = [
        # ローソク足
        go.Candlestick(yaxis="y1", x=rdf.index, open=rdf["Open"], high=rdf["High"], low=rdf["Low"], close=rdf["Close"],
                       increasing_line_color="red", decreasing_line_color="gray"),

        # 5日移動平均線
        go.Scatter(yaxis="y1", x=rdf.index, y=rdf["ma5"], name="MA5", line={"color": "royalblue", "width": 1.2}),

        # 25日移動平均線
        go.Scatter(yaxis="y1", x=rdf.index, y=rdf["ma25"], name="MA25", line={"color": "lightseagreen", "width": 1.2}),

        # ゴールデンクロス
        go.Scatter(yaxis="y1", x=gc_df.index, y=gc_df["gc"], name="Golden Cross", mode="markers",
                   marker={"size": 15, "color": "purple"}, opacity=0.6),

        # デッドクロス
        go.Scatter(yaxis="y1", x=dc_df.index, y=dc_df["dc"], name="Dead Cross", mode="markers",
                   marker={"size": 15, "color": "black", "symbol": "x"}, opacity=0.8),

        # ボリンジャーバンド
        go.Scatter(yaxis="y1", x=rdf.index, y=rdf["upper2"], line={"color": "lavender", "width": 0}, showlegend=False),
        go.Scatter(yaxis="y1", x=rdf.index, y=rdf["lower2"], name="BB", line={"color": "lavender", "width": 0},
                   fill="tonexty", fillcolor="rgba(170,170,170,.2)"),

        # MACD
        go.Scatter(yaxis="y3", x=rdf.index, y=rdf["macd"], name="macd", line={"color": "magenta", "width": 1}),
        go.Scatter(yaxis="y3", x=rdf.index, y=rdf["macd_signal"], name="signal", line={"color": "green", "width": 1}),
        go.Bar(yaxis="y3", x=rdf.index, y=rdf["hist"], name="histgram", marker={"color": "slategray"}),

        # RSI
        go.Scatter(yaxis="y4", x=rdf.index, y=rdf["rsi14"], name="RSI14", line={"color": "magenta", "width": 1}),
        go.Scatter(yaxis="y4", x=rdf.index, y=rdf["rsi28"], name="RSI28", line={"color": "green", "width": 1}),
        # 補助線
        go.Scatter(yaxis="y4", x=rdf.index, y=rdf["30"], line={"color": "black", "width": 0.5}, showlegend=False),
        go.Scatter(yaxis="y4", x=rdf.index, y=rdf["70"], line={"color": "black", "width": 0.5}, showlegend=False),

        # ストキャスティクス
        go.Scatter(yaxis="y5", x=rdf.index, y=rdf["slowK"], name="slowK", line={"color": "magenta", "width": 1}),
        go.Scatter(yaxis="y5", x=rdf.index, y=rdf["slowD"], name="slowD", line={"color": "green", "width": 1}),
        # 補助線
        go.Scatter(yaxis="y5", x=rdf.index, y=rdf["20"], line={"color": "black", "width": 0.5}, showlegend=False),
        go.Scatter(yaxis="y5", x=rdf.index, y=rdf["80"], line={"color": "black", "width": 0.5}, showlegend=False),

        # 出来高
        go.Bar(yaxis="y6", x=rdf.index, y=rdf["Volume"], name="Volume", marker={"color": "slategray"}),
    ]

    fig = go.Figure(layout=go.Layout(layout), data=data)
    fig.update_layout({
        "xaxis": {
            "tickvals": rdf.index[::2],
            "ticktext": ["{}-{}".format(x.split("-")[0], x.split("-")[1]) for x in rdf.index[::2]],
        }
    })

    # 画面に出す代わりに、SVG の文字列にして返す
    svg = fig.to_image(format="svg", width=1000, height=1000).decode("utf-8")
    return svg