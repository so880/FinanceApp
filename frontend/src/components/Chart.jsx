import { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";

function Chart({ chart }) {
  const plotRef = useRef(null);

  // グラフを描く。データが届いたときに描き直す
  useEffect(() => {
    Plotly.react(plotRef.current, chart.data, chart.layout, {
      responsive: true,
      displayModeBar: false,
    });
  }, [chart]);

  // 画面から消えるときに、Plotly が持っているものを片付ける
  useEffect(() => {
    const plot = plotRef.current;
    return () => Plotly.purge(plot);
  }, []);

  return (
    <div>
      <p className="chart-note">
        カーソルを合わせると、その日の年月日と値が出ます。
      </p>
      <div className="chart">
        <div className="chart-plot" ref={plotRef} />
      </div>
    </div>
  );
}

export default Chart;
