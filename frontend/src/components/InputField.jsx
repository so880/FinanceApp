import { useState } from "react";

function InputField({ setPredictedData }) {
  const [companyCode, setCompanyCode] = useState("");
  const [status, setStatus] = useState("idle"); // idle / loading / error

  const hundleSubmit = (e) => {
    e.preventDefault();
    setStatus("loading");

    fetch(`http://127.0.0.1:5000/api/prediction/${companyCode}`)
      .then((response) => {
        if (!response.ok) {
          throw new Error(`status ${response.status}`);
        }
        return response.json();
      })
      .then((data) => {
        setPredictedData(data);
        setStatus("idle");
      })
      .catch((error) => {
        console.error("Error:", error);
        setStatus("error");
      });
  };

  return (
    <form className="code-form" onSubmit={hundleSubmit}>
      <label htmlFor="companyCode">銘柄コード</label>
      <div className="code-row">
        <input
          type="text"
          id="companyCode"
          inputMode="numeric"
          placeholder="9434"
          required
          value={companyCode}
          onChange={(e) => setCompanyCode(e.target.value)}
        />
        <button type="submit" disabled={status === "loading"}>
          {status === "loading" ? "計算中" : "予測する"}
        </button>
      </div>

      {status === "idle" && (
        <p className="form-note">4桁の数字を入れてください。例：9434</p>
      )}
      {status === "loading" && (
        <p className="form-note">
          計算しています。10秒ほどかかります。
        </p>
      )}
      {status === "error" && (
        <p className="form-note error">
          結果を取得できませんでした。銘柄コードと、Flask
          が起動しているかを確認してください。
        </p>
      )}
    </form>
  );
}

export default InputField;
