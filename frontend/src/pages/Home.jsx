import { useState } from "react";


export default function Home() {
  const [predictedData, setPredictedData] = useState(null);

  return (
    <>
    <InputField setPredictedData={setPredictedData} />
    {predictedData && (
      <div>
        <h2>予想結果</h2>
        <p>精度 {predictedData.accurancy}</p>
        <p>確率 {predictedData.probability}</p>
        <h2>グラフ表示</h2>
        <div>{predictedData.chart}</div>
      </div>
    )}
    </>
  );
}