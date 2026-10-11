import os
import json
import datetime
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def create_news_table(conn):
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS news (
            Id INTEGER PRIMARY KEY AUTOINCREMENT,
            Code TEXT NOT NULL,
            Date TEXT NOT NULL,
            Title TEXT NOT NULL,
            Url TEXT,
            Impact INTEGER,
            EventCategory TEXT,
            EventType TEXT,
            FetchedAt TEXT NOT NULL,
            UNIQUE (Code, Date, Title)
        )
        """
    )
    conn.commit()


def parse_news(response_text):
    text = response_text.strip()

    # ```json ... ``` の形で返ってきた場合は、記号を取り除く
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[len("json"):]

    return json.loads(text)


def save_news(companyCode, news_list, conn):
    fetched_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    rows = []
    for news in news_list:
        rows.append(
            (
                companyCode,
                news["date"],
                news["title"],
                news.get("url"),
                news.get("impact"),
                news.get("event_category"),
                news.get("event_type"),
                fetched_at,
            )
        )

    conn.executemany(
        "INSERT OR IGNORE INTO news (Code, Date, Title, Url, Impact, EventCategory, EventType, FetchedAt) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()


def Gemini_news(companyCode, conn):
    company_code = companyCode

    end_date = pd.Timestamp.today().normalize()        # 今日の日付(時刻は0時0分にそろえる)
    start_date = end_date - pd.DateOffset(years=10)    # 10年前の同じ日

    end_date = end_date.strftime("%Y-%m-%d")           # "2026-10-10" の形の文字列にする
    start_date = start_date.strftime("%Y-%m-%d")       # "2016-10-10"

    prompt = f"""
    あなたはプロの金融ニュースアナリストです。
    以下の【対象企業】について、【指定期間】に実際に報道されたニュースを収集し、指定されたJSONフォーマットで出力してください。

    【対象企業】
    銘柄コード：{company_code}

    【指定期間】
    {start_date} から {end_date} まで

    【指示およびルール】
    1. 指定期間内に報道された実在するニュースのみを抽出してください。事実として確認できないニュースや架空のURLは絶対に書かないでください。
    2. 抽出した各ニュースについて、以下のフォーマットのJSONリストとして出力してください。Markdownのコードブロックなどは含めず、純粋なJSON文字列のみを返してください。
    [
    {{
        "date": "YYYY-MM-DD",
        "title": "ニュースの見出し",
        "url": "ニュースのURL",
        "impact": 4,
        "event_category": "定例イベント",
        "event_type": "決算発表"
    }}
    ]

    3. "impact"（影響度）は、ニュースの見出しが株価に与えると考えられる影響の方向と大きさを、以下の1〜5の5段階の整数で評価してください。
    - 5: 大きくプラスに変化（株価が大幅に上昇するレベル）
    - 4: プラスに変化（株価が上昇するレベル）
    - 3: 変化なし（株価への影響はほぼない）
    - 2: マイナスに変化（株価が下落するレベル）
    - 1: 大きくマイナスに変化（株価が大幅に下落するレベル）

    4. "event_category"（イベント区分）は、毎年同じ時期に起こる定例行事かどうかを区別するため、必ず以下の2つのいずれかを設定してください。
    - "定例イベント"
    - "非定例イベント"

    5. "event_type"（イベントの種類）は、"event_category" が「定例イベント」の場合のみ、その具体的な種類（例："株主総会", "決算発表", "権利落ち日" など）を分類して記載してください。「非定例イベント」の場合は `null` を設定してください。

    6. 【重要】"impact" の判定は、その後の実際の株価の動き（結果）は一切考慮せず、あくまで「ニュースの見出しが発表された時点での客観的な情報」のみを見て評価してください。
    """

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
            ),
        )
        news_list = parse_news(response.text)
        create_news_table(conn)
        save_news(companyCode, news_list, conn)
    except Exception as e:
        print("Gemini_news でエラー:", e)