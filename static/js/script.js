let monitorInterval = null;
let isMonitoring = false;
let currentEmotionState = "Neutral";
let lastAlertTime = ""; // To prevent spamming alerts

// --- 1. INITIALIZATION ---
function initializeSystem() {
  const id = document.getElementById("input-id").value;
  const name = document.getElementById("input-name").value;
  const cond = document.getElementById("input-condition").value;

  document.getElementById("display-id").innerText = id;
  document.getElementById("display-name").innerText = name;
  document.getElementById("display-condition").innerText = cond;

  document.getElementById("login-overlay").style.display = "none";
  document.getElementById("main-dashboard").style.display = "flex";
}

// --- 2. CHARTS SETUP ---
// Ensure the elements exist before creating charts
if (document.getElementById("eegChart")) {
    const ctxEEG = document.getElementById("eegChart").getContext("2d");
    const totalPoints = 50; 
    const initialData = Array(totalPoints).fill(0);

    var eegChart = new Chart(ctxEEG, {
      type: "line",
      data: {
        labels: Array(totalPoints).fill(""),
        datasets: [{
            label: "Voltage (uV)",
            data: initialData,
            borderColor: "#58a6ff",
            borderWidth: 2,
            pointRadius: 0,
            tension: 0.4,
            fill: false
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        scales: { y: { min: -4, max: 4, display: false }, x: { display: false } },
        plugins: { legend: { display: false } },
      },
    });
}

if (document.getElementById("probChart")) {
    const ctxProb = document.getElementById("probChart").getContext("2d");
    var probChart = new Chart(ctxProb, {
      type: "bar",
      data: {
        labels: ["Neutral", "Sad", "Fear", "Happy", "Anxiety"],
        datasets: [{
            label: "Probability",
            data: [0, 0, 0, 0, 0],
            backgroundColor: ["#636EFA", "#AB63FA", "#EF553B", "#00CC96", "#FFA15A"],
            borderRadius: 5,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 200 },
        scales: {
          y: { beginAtZero: true, max: 100, grid: { color: "#30363d" } },
          x: { grid: { display: false } },
        },
        plugins: { legend: { display: false } },
      },
    });
}

// --- 3. MONITORING LOGIC ---
function startMonitoring() {
  if (isMonitoring) return;
  isMonitoring = true;
  
  // UI Updates
  document.getElementById("startBtn").disabled = true;
  document.getElementById("stopBtn").disabled = false;
  
  const statusBox = document.getElementById("connection-status");
  statusBox.innerHTML = "🟢 Live Stream Active";
  statusBox.className = "status-box status-active"; 
  statusBox.style.color = "#00cc96";
  statusBox.style.borderColor = "#00cc96";

  // Start Loop (1000ms = 1 second)
  if (monitorInterval) clearInterval(monitorInterval);
  monitorInterval = setInterval(fetchData, 1000);
}

function stopMonitoring() {
  isMonitoring = false;
  clearInterval(monitorInterval);
  monitorInterval = null;
  
  document.getElementById("startBtn").disabled = false;
  document.getElementById("stopBtn").disabled = true;
  
  const statusBox = document.getElementById("connection-status");
  statusBox.innerHTML = "⚪ Standby";
  statusBox.className = "status-box";
  statusBox.style.color = "#888";
  statusBox.style.borderColor = "#30363d";
}

async function fetchData() {
  if (!isMonitoring) return;

  try {
    // === FIX IS HERE: Changed /api/update_data to /get_patient_data ===
    // This matches the route defined in your app.py line 173
    const response = await fetch("/get_patient_data");
    const data = await response.json();

    if(data.error) {
        console.error("Server Error:", data.error);
        return;
    }

    // -- Update Text --
    const emotionEl = document.getElementById("emotion-text");
    if(emotionEl) emotionEl.innerText = data.emotion;
    
    const confEl = document.getElementById("conf-text");
    if(confEl) confEl.innerText = data.confidence.toFixed(1) + "%";

    // -- Color Logic --
    if(emotionEl) {
        if (["Fear", "Anxiety"].includes(data.emotion)) {
          emotionEl.style.color = "#EF553B"; // Red
        } else if (data.emotion === "Happy") {
          emotionEl.style.color = "#00CC96"; // Green
        } else {
          emotionEl.style.color = "#58a6ff"; // Blue
        }
    }

    // -- Update EEG Wave --
    if (typeof eegChart !== 'undefined') {
        eegChart.data.datasets[0].data = data.eeg_chunk;
        eegChart.update();
    }

    // -- Update Probability Bars --
    if (typeof probChart !== 'undefined' && data.probabilities) {
        const percentProbs = data.probabilities.map((p) => p * 100);
        probChart.data.datasets[0].data = percentProbs;
        probChart.update();
    }

    // -- Alert Log Logic --
    if (["Fear", "Anxiety"].includes(data.emotion)) {
        // Prevent duplicate logs for the same timestamp
        if (data.timestamp !== lastAlertTime) {
            lastAlertTime = data.timestamp;
            
            const feed = document.getElementById("alert-feed");
            if (feed) {
                // Remove placeholder if exists
                const placeholder = feed.querySelector(".placeholder-text");
                if (placeholder) placeholder.remove();
                
                const item = document.createElement("div");
                item.className = "alert-item alert-high";
                // Styling
                item.style.padding = "8px";
                item.style.borderBottom = "1px solid #333";
                item.style.color = "#ff7b72";
                
                item.innerHTML = `<span>⚠️ ${data.emotion.toUpperCase()} DETECTED</span> <span style="float:right; opacity:0.7">${data.timestamp}</span>`;
                feed.prepend(item);
                
                // Keep list size manageable (Max 8 items)
                if (feed.children.length > 8) feed.removeChild(feed.lastChild);
            }
        }
    }
  } catch (error) {
    console.error("Connection Error:", error);
  }
}

// --- 4. PROFESSIONAL PDF GENERATION ---
async function downloadPDFReport() {
    const { jsPDF } = window.jspdf;
    const doc = new jsPDF();

    // HEADER
    doc.setFillColor(13, 17, 23);
    doc.rect(0, 0, 210, 40, 'F');
    doc.setTextColor(255, 255, 255);
    doc.setFontSize(22);
    doc.text("NeuroSense Medical Report", 20, 20);
    doc.setFontSize(10);
    doc.text("Automated EEG Emotion Monitoring System", 20, 28);

    // PATIENT DETAILS
    const currentName = document.getElementById('display-name') ? document.getElementById('display-name').innerText : "Unknown";
    const currentID = document.getElementById('display-id') ? document.getElementById('display-id').innerText : "--";
    const currentCond = document.getElementById('display-condition') ? document.getElementById('display-condition').innerText : "--";
    const date = new Date().toLocaleString();

    doc.setTextColor(0, 0, 0);
    doc.setFontSize(14);
    doc.text("Patient Information", 20, 60);
    
    doc.setFontSize(11);
    doc.text(`Patient Name: ${currentName}`, 30, 75);
    doc.text(`Patient ID: ${currentID}`, 30, 85);
    doc.text(`Condition: ${currentCond}`, 110, 75);
    doc.text(`Report Date: ${date}`, 110, 85);

    // ALERT LOG
    doc.setFontSize(14);
    doc.setTextColor(200, 0, 0); 
    doc.text("Critical Event Log", 20, 120);
    doc.line(20, 122, 60, 122);

    doc.setFontSize(10);
    doc.setTextColor(0, 0, 0);

    const feed = document.getElementById('alert-feed');
    const items = feed ? feed.getElementsByClassName('alert-item') : [];
    let yPos = 135;

    if (items.length === 0) {
        doc.setFont("helvetica", "italic");
        doc.text("No critical emotional shifts detected during this session.", 20, yPos);
    } else {
        doc.setFillColor(230, 230, 230);
        doc.rect(20, yPos-5, 170, 8, 'F');
        doc.setFont("helvetica", "bold");
        doc.text("Event Type", 25, yPos);
        doc.text("Timestamp", 150, yPos);
        yPos += 10;

        doc.setFont("helvetica", "normal");

        for (let item of items) {
            let rawText = item.innerText;
            let cleanText = rawText.replace(/⚠️/g, "").replace(/🔴/g, "").trim();
            
            // Extract time
            let timeMatch = cleanText.match(/\d{1,2}:\d{2}:\d{2}/);
            let eventTime = timeMatch ? timeMatch[0] : "--:--:--";
            let eventName = cleanText.replace(eventTime, "").replace("DETECTED", "").trim();

            if (eventName.includes("HIGH STRESS") || eventName.includes("FEAR") || eventName.includes("ANXIETY")) {
                doc.setTextColor(220, 53, 69); // Red
            } else {
                doc.setTextColor(0, 0, 0);
            }
            
            doc.text(`•  ${eventName}`, 25, yPos);
            doc.setTextColor(100, 100, 100);
            doc.text(eventTime, 150, yPos);
            
            yPos += 10;
            if (yPos > 270) { doc.addPage(); yPos = 20; }
        }
    }

    doc.save(`NeuroSense_Report_${currentName}.pdf`);
}