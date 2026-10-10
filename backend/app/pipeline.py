import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import talib as ta

FEATURES = ["ret1", "ret5", "dev5", "dev25", "rsi14", "macd_hist", "bb_pos", "atr_rate", "vol_rate"]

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

# ---------- ここから下はグラフ ----------

# 目印の色。上に行きすぎ（RSI 70 以上・+2σ 超え）と、下に行きすぎ（RSI 30 以下・-2σ 割れ）で分ける
COLOR_OVER = "#e8590c"
COLOR_UNDER = "#1971c2"

# グラフの段。上から順に (名前, y軸の名前, 注釈の名前)
PANELS = [
    ("price", "yaxis", "legend"),
    ("macd", "yaxis3", "legend3"),
    ("rsi", "yaxis4", "legend4"),
    ("stc", "yaxis5", "legend5"),
    ("volume", "yaxis6", "legend6"),
]


def find_runs(flags):
    """True が続いている区間を (最初の位置, 最後の位置) の一覧にする"""
    runs = []
    start = None
    for i, flag in enumerate(flags):
        if flag and start is None:
            start = i
        if not flag and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(flags) - 1))
    return runs


def make_ellipses(flags, low, high, pad, yref, color):
    """True が続いている区間ごとに、その区間の値を囲む楕円を作る

    flags: 囲みたい日が True の一覧 / low, high: その日の下端と上端の値
    pad: 上下に足す余白 / yref: どの段に描くか（"y1" や "y4"）
    """
    low, high = list(low), list(high)
    ellipses = []
    for first, last in find_runs(list(flags)):
        bottom = min(low[first:last + 1])
        top = max(high[first:last + 1])
        center_x = (first + last) / 2
        center_y = (bottom + top) / 2
        # 四角形の角まで楕円の中に入れるために、半径を √2 倍にする
        radius_x = (last - first) / 2 * np.sqrt(2) + 1.2
        radius_y = (top - bottom) / 2 * np.sqrt(2) + pad
        ellipses.append({
            "type": "circle",
            "xref": "x", "yref": yref,
            # 横軸は「左から何番目の日か」で指定する
            "x0": center_x - radius_x, "x1": center_x + radius_x,
            "y0": center_y - radius_y, "y1": center_y + radius_y,
            "line": {"color": color, "width": 2},
        })
    return ellipses


def panel_domains():
    """各段の縦の位置（0 が一番下、1 が一番上）を決める"""
    heights = {"price": 0.54, "macd": 0.095, "rsi": 0.095, "stc": 0.095, "volume": 0.095}

    gap = (1 - sum(heights.values())) / (len(PANELS) - 1)  # 段と段のすき間

    domains = {}
    top = 1.0
    for name, _, _ in PANELS:
        bottom = max(top - heights[name], 0.0)
        domains[name] = [round(bottom, 3), round(top, 3)]
        top = bottom - gap
    return domains


def make_panel_layout():
    """レイアウトのうち、段の位置に関わる部分だけを作る（y軸の範囲と、注釈の位置）"""
    domains = panel_domains()
    panel_layout = {}
    for name, axis, legend in PANELS:
        panel_layout[axis] = {"domain": domains[name]}
        panel_layout[legend] = {"y": domains[name][1]}
    return panel_layout


def make_chart(companyCode, df, days=100):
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

    # 終値が +2σ の線以上 / -2σ の線以下になった日
    df["bb_over"] = close >= upper2
    df["bb_under"] = close <= lower2

    # MACD、シグナル、ヒストグラムを算出
    macd, macdsignal, hist = ta.MACD(close, fastperiod=12, slowperiod=26, signalperiod=9)
    df["macd"] = macd
    df["macd_signal"] = macdsignal
    df["hist"] = hist

    # MACD のゴールデンクロス・デッドクロス（MACD の線が、シグナルの線を抜けた日）
    # 移動平均線のときと同じやり方で求める
    macd, macdsignal = df["macd"], df["macd_signal"]
    macd_cross = macd > macdsignal

    macd_cross_shift = macd_cross.shift(1)
    temp_macd_gc = (macd_cross != macd_cross_shift) & (macd_cross == True)
    temp_macd_dc = (macd_cross != macd_cross_shift) & (macd_cross == False)

    # 発生日であればMACDの値、それ以外はNaN
    df["macd_gc"] = [m if g == True else np.nan for g, m in zip(temp_macd_gc, macd)]
    df["macd_dc"] = [m if d == True else np.nan for d, m in zip(temp_macd_dc, macd)]

    # RSI
    rsi14 = ta.RSI(close, timeperiod=14)
    rsi28 = ta.RSI(close, timeperiod=28)
    df["rsi14"], df["rsi28"] = rsi14, rsi28

    # RSI14 が 70 以上 / 30 以下になった日
    df["rsi_over"] = rsi14 >= 70
    df["rsi_under"] = rsi14 <= 30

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

    # カーソルを合わせたときに年月日が出るように、年-月-日の形にする
    rdf.index = pd.to_datetime(rdf.index).strftime("%Y-%m-%d")

    # 印を打つ日だけ値を入れて、それ以外の日は NaN にする（NaN の日には印が出ない）
    rdf["bb_over_mark"] = rdf["Close"].where(rdf["bb_over"])
    rdf["bb_under_mark"] = rdf["Close"].where(rdf["bb_under"])
    rdf["rsi_over_mark"] = rdf["rsi14"].where(rdf["rsi_over"])
    rdf["rsi_under_mark"] = rdf["rsi14"].where(rdf["rsi_under"])

    # カーソルを合わせたときに、値の横に出す言葉。印のある日だけ言葉を入れて、それ以外の日は空にする
    rdf["ma_note"] = ""
    rdf.loc[rdf["gc"].notna(), "ma_note"] = "← ゴールデンクロス"
    rdf.loc[rdf["dc"].notna(), "ma_note"] = "← デッドクロス"

    rdf["macd_note"] = ""
    rdf.loc[rdf["macd_gc"].notna(), "macd_note"] = "← ゴールデンクロス"
    rdf.loc[rdf["macd_dc"].notna(), "macd_note"] = "← デッドクロス"

    rdf["bb_over_note"] = ""
    rdf.loc[rdf["bb_over"], "bb_over_note"] = "← 終値が+2σ以上"

    rdf["bb_under_note"] = ""
    rdf.loc[rdf["bb_under"], "bb_under_note"] = "← 終値が-2σ以下"

    rdf["rsi_note"] = ""
    rdf.loc[rdf["rsi_over"], "rsi_note"] = "← 70以上"
    rdf.loc[rdf["rsi_under"], "rsi_note"] = "← 30以下"

    # 楕円。ボリンジャーバンドはその日の安値から高値まで、RSI は RSI14 の値を囲む
    price_pad = (rdf["High"].max() - rdf["Low"].min()) * 0.03
    shapes = (
        make_ellipses(rdf["bb_over"], rdf["Low"], rdf["High"], price_pad, "y1", COLOR_OVER)
        + make_ellipses(rdf["bb_under"], rdf["Low"], rdf["High"], price_pad, "y1", COLOR_UNDER)
        + make_ellipses(rdf["rsi_over"], rdf["rsi14"], rdf["rsi14"], 5, "y4", COLOR_OVER)
        + make_ellipses(rdf["rsi_under"], rdf["rsi14"], rdf["rsi14"], 5, "y4", COLOR_UNDER)
    )

    # 注釈（線や印の説明）。段ごとに1つずつ、その段の右横に置く
    legend = {"x": 1.01, "xanchor": "left", "yanchor": "top", "font": {"size": 11}, "traceorder": "normal"}

    layout = {
        "height": 1100,
        "margin": {"l": 70, "r": 200, "t": 50, "b": 80},
        "title": {"text": "{}".format(companyCode), "x": 0.5},
        "xaxis": {
            "type": "category",  # 土日を詰めて並べるために、日付ではなく「項目」として扱う
            "anchor": "y6",  # 日付の目盛りは、一番下の段（出来高）の下に出す
            "rangeslider": {"visible": False},
            "fixedrange": True,
            # カーソルの位置に、全部の段を通る縦線を出す（どれが先に起こったかを見比べるため）
            "showspikes": True, "spikemode": "across", "spikesnap": "cursor",
            "spikethickness": 1, "spikecolor": "gray", "spikedash": "dot",
        },
        # hoverformat は、カーソルを合わせたときに出す数字の桁数
        "yaxis1": {"title": "価格（円）", "tickformat": ",", "hoverformat": ",.1f", "fixedrange": True},
        "yaxis3": {"title": "MACD", "hoverformat": ".2f", "fixedrange": True},  # MACD
        "yaxis4": {"title": "RSI", "range": [0, 100], "tickvals": [0, 30, 70, 100], "ticktext": ["0", "30", "70", "100"], "hoverformat": ".1f",
                   "fixedrange": True},  # RSI
        "yaxis5": {"title": "STC", "range": [0, 100], "tickvals": [0, 20, 80, 100], "ticktext": ["0", "20", "80", "100"], "hoverformat": ".1f",
                   "fixedrange": True},  # ストキャスティクス
        "yaxis6": {"title": "出来高", "hoverformat": ",", "fixedrange": True},  # 出来高
        "legend": legend, "legend3": legend, "legend4": legend, "legend5": legend, "legend6": legend,
        "shapes": shapes,
        "hovermode": "x unified",  # カーソルを合わせた日の年月日と、その日の値をまとめて出す
        "dragmode": False,
        "plot_bgcolor": "light blue",
    }

    data = [
        # ローソク足
        go.Candlestick(yaxis="y1", x=rdf.index, open=rdf["Open"], high=rdf["High"], low=rdf["Low"], close=rdf["Close"],
                       name="ローソク足", increasing_line_color="red", decreasing_line_color="gray"),

        # 5日移動平均線
        # text と hovertemplate は、カーソルを合わせたときの表示（値のあとに、上で作った言葉を出す）
        go.Scatter(yaxis="y1", x=rdf.index, y=rdf["ma5"], name="MA5", line={"color": "royalblue", "width": 1.2},
                   text=rdf["ma_note"], hovertemplate="%{y} %{text}"),

        # 25日移動平均線
        go.Scatter(yaxis="y1", x=rdf.index, y=rdf["ma25"], name="MA25", line={"color": "lightseagreen", "width": 1.2}),

        # ゴールデンクロス（5日と25日の移動平均線）
        go.Scatter(yaxis="y1", x=rdf.index, y=rdf["gc"], name="ゴールデンクロス(5日・25日)", mode="markers",
                   marker={"size": 15, "color": "purple"}, opacity=0.6, hoverinfo="skip"),

        # デッドクロス（5日と25日の移動平均線）
        go.Scatter(yaxis="y1", x=rdf.index, y=rdf["dc"], name="デッドクロス(5日・25日)", mode="markers",
                   marker={"size": 15, "color": "black", "symbol": "x"}, opacity=0.8, hoverinfo="skip"),

        # ボリンジャーバンド
        go.Scatter(yaxis="y1", x=rdf.index, y=rdf["upper2"], name="+2σ", line={"color": "slategray", "width": 0.8},
                   showlegend=False, text=rdf["bb_over_note"], hovertemplate="%{y} %{text}"),
        go.Scatter(yaxis="y1", x=rdf.index, y=rdf["lower2"], name="-2σ", line={"color": "slategray", "width": 0.8},
                   fill="tonexty", fillcolor="rgba(170,170,170,.2)", showlegend=False,
                   text=rdf["bb_under_note"], hovertemplate="%{y} %{text}"),
        # 注釈に「帯」として1つだけ出すための、中身のない線
        go.Scatter(yaxis="y1", x=[None], y=[None], name="ボリンジャーバンド(25日・±2σ)", mode="lines",
                   line={"color": "slategray", "width": 0.8}, hoverinfo="skip"),

        # 終値が ±2σ を超えた日（楕円で囲んだところ）
        go.Scatter(yaxis="y1", x=rdf.index, y=rdf["bb_over_mark"], name="終値が+2σ以上(楕円)", mode="markers",
                   marker={"size": 7, "color": COLOR_OVER, "symbol": "circle-open", "line": {"width": 2}}, hoverinfo="skip"),
        go.Scatter(yaxis="y1", x=rdf.index, y=rdf["bb_under_mark"], name="終値が-2σ以下(楕円)", mode="markers",
                   marker={"size": 7, "color": COLOR_UNDER, "symbol": "circle-open", "line": {"width": 2}}, hoverinfo="skip"),

        # MACD
        go.Scatter(yaxis="y3", x=rdf.index, y=rdf["macd"], name="MACD(12日・26日)", legend="legend3",
                   line={"color": "magenta", "width": 1}, text=rdf["macd_note"], hovertemplate="%{y} %{text}"),
        go.Scatter(yaxis="y3", x=rdf.index, y=rdf["macd_signal"], name="シグナル(9日)", legend="legend3",
                   line={"color": "green", "width": 1}),
        go.Bar(yaxis="y3", x=rdf.index, y=rdf["hist"], name="ヒストグラム", legend="legend3",
               marker={"color": "slategray"}),

        # MACD のゴールデンクロス・デッドクロス
        go.Scatter(yaxis="y3", x=rdf.index, y=rdf["macd_gc"], name="ゴールデンクロス", legend="legend3",
                   mode="markers", marker={"size": 11, "color": "purple"}, opacity=0.6, hoverinfo="skip"),
        go.Scatter(yaxis="y3", x=rdf.index, y=rdf["macd_dc"], name="デッドクロス", legend="legend3",
                   mode="markers", marker={"size": 11, "color": "black", "symbol": "x"}, opacity=0.8, hoverinfo="skip"),

        # RSI
        go.Scatter(yaxis="y4", x=rdf.index, y=rdf["rsi14"], name="RSI14", legend="legend4",
                   line={"color": "magenta", "width": 1}, text=rdf["rsi_note"], hovertemplate="%{y} %{text}"),
        go.Scatter(yaxis="y4", x=rdf.index, y=rdf["rsi28"], name="RSI28", legend="legend4",
                   line={"color": "green", "width": 1}),
        # 補助線
        go.Scatter(yaxis="y4", x=rdf.index, y=rdf["30"], line={"color": "black", "width": 0.5}, showlegend=False,
                   hoverinfo="skip"),
        go.Scatter(yaxis="y4", x=rdf.index, y=rdf["70"], line={"color": "black", "width": 0.5}, showlegend=False,
                   hoverinfo="skip"),

        # RSI14 が 70 以上・30 以下の日（楕円で囲んだところ）
        go.Scatter(yaxis="y4", x=rdf.index, y=rdf["rsi_over_mark"], name="RSI14が70以上(楕円)", legend="legend4",
                   mode="markers", marker={"size": 5, "color": COLOR_OVER}, hoverinfo="skip"),
        go.Scatter(yaxis="y4", x=rdf.index, y=rdf["rsi_under_mark"], name="RSI14が30以下(楕円)", legend="legend4",
                   mode="markers", marker={"size": 5, "color": COLOR_UNDER}, hoverinfo="skip"),

        # ストキャスティクス
        go.Scatter(yaxis="y5", x=rdf.index, y=rdf["slowK"], name="slowK", legend="legend5",
                   line={"color": "magenta", "width": 1}),
        go.Scatter(yaxis="y5", x=rdf.index, y=rdf["slowD"], name="slowD", legend="legend5",
                   line={"color": "green", "width": 1}),
        # 補助線
        go.Scatter(yaxis="y5", x=rdf.index, y=rdf["20"], line={"color": "black", "width": 0.5}, showlegend=False,
                   hoverinfo="skip"),
        go.Scatter(yaxis="y5", x=rdf.index, y=rdf["80"], line={"color": "black", "width": 0.5}, showlegend=False,
                   hoverinfo="skip"),

        # 出来高
        go.Bar(yaxis="y6", x=rdf.index, y=rdf["Volume"], name="出来高", legend="legend6",
               marker={"color": "slategray"}),
    ]

    fig = go.Figure(layout=go.Layout(layout), data=data)
    fig.update_layout({
        "xaxis": {
            "categoryorder": "array",
            "categoryarray": list(rdf.index),
            "tickvals": list(rdf.index[::5]),  # 目盛りは5営業日ごと
        }
    })
    fig.update_layout(make_panel_layout())  # 各段の縦の位置

    # 画像にはせず、グラフの中身（線のデータとレイアウト）をそのまま返す。描くのは画面側（Plotly.js）
    chart = json.loads(fig.to_json())

    return chart
