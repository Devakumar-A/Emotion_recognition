const ctx = document.getElementById('eegChart').getContext('2d');
const chart = new Chart(ctx, {
    type: 'line',
    data: {
        labels: Array(50).fill(''),
        datasets: [{ label: 'Remote Stream', data: Array(50).fill(0), borderColor: '#58a6ff', borderWidth: 2, pointRadius: 0, tension: 0.4 }]
    },
    options: { animation: false, scales: { x: {display: false}, y: {display: false, min: -3, max: 3} }, plugins: {legend: {display: false}} }
});

// POLLING (ONLY READS DB)
setInterval(async () => {
    try {
        const res = await fetch(`/api/read_data/${TARGET_PID}`); // HITS READ ENDPOINT
        const data = await res.json();

        // Update Dashboard
        const emoEl = document.getElementById('emotion-text');
        emoEl.innerText = data.emotion;
        document.getElementById('conf-text').innerText = data.confidence + "%";

        // Colors
        if(['Fear', 'Anxiety'].includes(data.emotion)) emoEl.style.color = "#da3633";
        else if(data.emotion === 'Happy') emoEl.style.color = "#00cc96";
        else emoEl.style.color = "#58a6ff";

        // Update Chart
        chart.data.datasets[0].data = data.wave;
        chart.update();

        // Update Alerts
        const feed = document.getElementById('alert-feed');
        feed.innerHTML = ""; // Clear and redraw
        data.alerts.slice().reverse().forEach(alert => {
            const item = document.createElement('div');
            item.className = 'alert-item';
            item.innerHTML = `<strong>${alert.time}</strong>: ${alert.msg}`;
            feed.appendChild(item);
        });

    } catch(e) { console.error(e); }
}, 1000);