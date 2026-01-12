// ======================================================
// Rossmann Sales Predictor - JavaScript
// ======================================================

const API_URL = "http://localhost:8000/predict";
const HEALTH_URL = "http://localhost:8000/health";

// ======================================================
// Check API Status
// ======================================================
async function checkApiStatus() {
    const statusEl = document.getElementById("api-status");
    try {
        const response = await fetch(HEALTH_URL);
        if (response.ok) {
            statusEl.innerHTML = '<span class="status-dot"></span><span>API Online</span>';
            statusEl.className = "api-status online";
        } else {
            throw new Error("API unhealthy");
        }
    } catch (err) {
        statusEl.innerHTML = '<span class="status-dot"></span><span>API Offline</span>';
        statusEl.className = "api-status offline";
    }
}

// Check on load
checkApiStatus();
// Check every 30 seconds
setInterval(checkApiStatus, 30000);

// ======================================================
// Populate Months Dropdown
// ======================================================
const monthSelect = document.getElementById("CompetitionOpenSinceMonth");
const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
months.forEach((month, i) => {
    const opt = document.createElement("option");
    opt.value = i + 1;
    opt.text = `${i + 1} - ${month}`;
    if (i + 1 === 9) opt.selected = true;
    monthSelect.appendChild(opt);
});

// Model is fixed to XGBoost
const modelInput = document.getElementById("model");

// ======================================================
// Form Submission
// ======================================================
document.getElementById("predict-form").addEventListener("submit", async function (e) {
    e.preventDefault();

    const payload = {
        Store: Number(document.getElementById("Store").value),
        Date: document.getElementById("Date").value,
        CompetitionDistance: Number(document.getElementById("CompetitionDistance").value),
        CompetitionOpenSinceMonth: Number(document.getElementById("CompetitionOpenSinceMonth").value),
        CompetitionOpenSinceYear: Number(document.getElementById("CompetitionOpenSinceYear").value),
        Promo: Number(document.getElementById("Promo").value),
        Promo2: Number(document.getElementById("Promo2").value),
        Promo2SinceWeek: Number(document.getElementById("Promo2SinceWeek").value),
        Promo2SinceYear: Number(document.getElementById("Promo2SinceYear").value),
        StateHoliday: document.getElementById("StateHoliday").value,
        SchoolHoliday: Number(document.getElementById("SchoolHoliday").value),
        StoreType: document.getElementById("StoreType").value,
        Assortment: document.getElementById("Assortment").value
    };

    const modelType = modelInput.value;
    const resultDiv = document.getElementById("result");
    const submitBtn = document.getElementById("submit-btn");
    const btnText = submitBtn.querySelector(".btn-text");
    const btnLoading = submitBtn.querySelector(".btn-loading");

    // Show loading state
    resultDiv.className = "result-box loading";
    resultDiv.innerHTML = "⏳ Predicting...";
    submitBtn.disabled = true;
    btnText.style.display = "none";
    btnLoading.style.display = "inline";

    try {
        const response = await fetch(`${API_URL}?model_type=${modelType}`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(payload)
        });

        const data = await response.json();

        if (response.ok) {
            resultDiv.className = "result-box success";
            resultDiv.innerHTML = `
                ✅ Prediction Successful!
                <div class="result-amount">€${data.predicted_sales.toLocaleString()}</div>
                <div style="font-size: 0.9rem; margin-top: 8px; opacity: 0.8;">
                    Store #${data.store_id} • ${data.date} • ${data.model_used.toUpperCase()}
                </div>
            `;
        } else {
            resultDiv.className = "result-box error";
            resultDiv.innerHTML = `❌ Error: ${data.detail || "API Error"}`;
        }
    } catch (err) {
        resultDiv.className = "result-box error";
        resultDiv.innerHTML = "❌ Cannot connect to API. Is the server running?";
        console.error(err);
    } finally {
        submitBtn.disabled = false;
        btnText.style.display = "inline";
        btnLoading.style.display = "none";
    }
});
