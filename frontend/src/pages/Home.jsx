import { useState } from "react";
import InputField from "../components/InputField";

export default function Home() {
  const [predictedData, setPredictedData] = useState(null);

  // 上がる確率（%）と、下がる確率（%）
  const up = predictedData ? Number(predictedData.probability) : 0;
  const down = 100 - up;

  return (
    <main className="page">
      <header className="page-head">
        <h1>次の取引日の値動き予測</h1>
        <p className="lead">
          銘柄コードを入れると、過去10年の日足から、次の取引日に上がる確率を計算します。
        </p>
      </header>

      <InputField setPredictedData={setPredictedData} />

      {predictedData && (
        <section className="result">
          <h2>予想結果</h2>
          <div className="scale">
            <div className="scale-ends">
              <p className="scale-end up">
                <span className="scale-word">上がる</span>
                <span className="scale-num">
                  {up.toFixed(1)}
                  <small>%</small>
                </span>
              </p>
              <p className="scale-end down">
                <span className="scale-word">下がる</span>
                <span className="scale-num">
                  {down.toFixed(1)}
                  <small>%</small>
                </span>
              </p>
            </div>
            <div className="scale-track">
              <div className="scale-up" style={{ width: `${up}%` }} />
            </div>
            <div className="scale-mid" />
            <p className="scale-mid-label">50%</p>
          </div>

          <p className="accuracy">
            精度（検証データでの正答率）
            <strong>{Number(predictedData.accurancy).toFixed(1)}%</strong>
          </p>

          <h2 className="chart-title">グラフ表示</h2>
          <div
            className="chart"
            dangerouslySetInnerHTML={{ __html: predictedData.chart }}
          />
        </section>
      )}
    </main>
  );
}
