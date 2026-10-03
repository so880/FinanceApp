import { useState } from "react";



function InputField({ setPredictedData }) {

  const [companyCode, setCompanyCode] = useState("task");

  const hundleSubmit = (e) => {
    e.preventDefault();
    
    fetch(`http://localhost:5000/api/prediction/${companyCode}`,{
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        companyCode: companyCode,
      }),
    })
    .then((response) => response.json())
    .then((data) => {
      setPredictedData(data);
    })
    .catch((error) => {
      console.error("Error:", error);
    });
  }

  return (
    <div>
      <form onSubmit={hundleSubmit}>
        <label htmlFor="companyCode">銘柄:</label>
        <input
          type="text"
          id="companyCode"
          value={companyCode}
          onChange={(e) => setCompanyCode(e.target.value)}
        />
      </form>
    </div>
  );
}

export default InputField;