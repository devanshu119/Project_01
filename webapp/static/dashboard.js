// SAR Oil Spill Detection — Dashboard JavaScript
// ===================================================

// --- Map Init ---
const map = L.map('map', { zoomControl: false }).setView([28.0, -90.0], 5);
L.control.zoom({ position: 'topright' }).addTo(map);
L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
    attribution: '&copy; OpenStreetMap &copy; CARTO', maxZoom: 19
}).addTo(map);
let imageOverlay = null;

// --- Tab Navigation ---
document.querySelectorAll('.nav-tab').forEach(tab => {
    tab.addEventListener('click', () => {
        document.querySelectorAll('.nav-tab').forEach(t => t.classList.remove('active'));
        document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
        tab.classList.add('active');
        document.getElementById('panel-' + tab.dataset.tab).classList.add('active');
        if (tab.dataset.tab === 'detection') setTimeout(() => map.invalidateSize(), 100);
    });
});

// --- Model Select ---
document.getElementById('model-select').addEventListener('change', e => {
    const names = { unet: 'U-Net', deeplab: 'DeepLabV3', attention_unet: 'Attention U-Net' };
    document.getElementById('model-status').textContent = `Model: ${names[e.target.value] || e.target.value} 2-Class`;
});

// --- Detection Tab ---
const fileInput = document.getElementById('file-input');
const fname = document.getElementById('fname');
const submitBtn = document.getElementById('submit-btn');
const submitIcon = document.getElementById('submit-icon');
const submitSpinner = document.getElementById('submit-spinner');
const uploadForm = document.getElementById('upload-form');
const resultsPanel = document.getElementById('results-panel');

fileInput.addEventListener('change', e => {
    if (e.target.files.length > 0) {
        fname.textContent = e.target.files[0].name;
        fname.style.color = 'var(--text-primary)';
        submitBtn.disabled = false;
    } else {
        fname.textContent = 'Upload SAR Image (.tif, .png, .jpg)';
        fname.style.color = 'var(--text-secondary)';
        submitBtn.disabled = true;
    }
});

function animateGauge(score, color) {
    const arc = document.getElementById('gauge-arc');
    const scoreEl = document.getElementById('gauge-score');
    const maxDash = 188.5;
    const target = (score / 100) * maxDash;
    arc.style.stroke = color;
    arc.style.transition = 'stroke-dasharray 1s ease-out';
    arc.setAttribute('stroke-dasharray', target + ' ' + maxDash);
    // Animate number
    let current = 0;
    const step = score / 30;
    const interval = setInterval(() => {
        current += step;
        if (current >= score) { current = score; clearInterval(interval); }
        scoreEl.textContent = Math.round(current);
    }, 30);
}

uploadForm.addEventListener('submit', async e => {
    e.preventDefault();
    if (fileInput.files.length === 0) return;

    const formData = new FormData();
    formData.append('file', fileInput.files[0]);
    formData.append('model', document.getElementById('model-select').value);

    submitBtn.disabled = true;
    submitIcon.style.display = 'none';
    submitSpinner.style.display = 'block';
    resultsPanel.style.display = 'none';
    if (imageOverlay) map.removeLayer(imageOverlay);

    try {
        const res = await fetch('/predict', { method: 'POST', body: formData });
        const data = await res.json();
        submitSpinner.style.display = 'none';
        submitIcon.style.display = 'block';
        submitBtn.disabled = false;

        if (res.ok && data.success) {
            // Severity gauge
            animateGauge(data.severity.score, data.severity.color);
            const badge = document.getElementById('severity-badge');
            badge.textContent = data.severity.level;
            badge.style.background = data.severity.color + '22';
            badge.style.color = data.severity.color;

            // Metrics
            document.getElementById('res-area').textContent = data.analysis.spill_area_km2;
            document.getElementById('res-count').textContent = data.analysis.num_spills;
            document.getElementById('res-dist').textContent = data.analysis.distance_to_coast_km || '—';
            document.getElementById('res-coverage').textContent = data.analysis.oil_coverage_pct;

            // Confidence
            const conf = data.analysis.confidence_pct;
            document.getElementById('conf-pct').textContent = conf.toFixed(1) + '%';
            document.getElementById('conf-bar').style.width = conf + '%';

            // Performance
            document.getElementById('res-model').textContent = data.analysis.model_display_name;
            document.getElementById('res-infer').textContent = data.analysis.inference_time_ms + ' ms';
            document.getElementById('res-pipeline').textContent = data.analysis.pipeline_time_ms + ' ms';

            resultsPanel.style.display = 'block';

            // Map overlay
            try {
                imageOverlay = L.imageOverlay(data.mask_image_url, data.bounds, { opacity: 0.8 }).addTo(map);
                map.fitBounds(data.bounds);
            } catch (err) { console.error('Map overlay error:', err); }
        } else {
            alert('Error: ' + (data.error || 'Unknown error'));
        }
    } catch (err) {
        submitSpinner.style.display = 'none';
        submitIcon.style.display = 'block';
        submitBtn.disabled = false;
        alert('Analysis failed. Check console.');
        console.error(err);
    }
});

// --- Comparison Tab ---
const cmpFile = document.getElementById('cmp-file');
const cmpRun = document.getElementById('cmp-run');

cmpFile.addEventListener('change', () => { cmpRun.disabled = !cmpFile.files.length; });

cmpRun.addEventListener('click', async () => {
    if (!cmpFile.files.length) return;
    cmpRun.disabled = true;
    cmpRun.textContent = 'Running...';

    const formData = new FormData();
    formData.append('file', cmpFile.files[0]);
    formData.append('model_a', document.getElementById('cmp-model-a').value);
    formData.append('model_b', document.getElementById('cmp-model-b').value);

    try {
        const res = await fetch('/compare', { method: 'POST', body: formData });
        const data = await res.json();
        cmpRun.textContent = 'Run Comparison';
        cmpRun.disabled = false;

        if (res.ok && data.success) {
            renderCompareCard('cmp-card-a', data.model_a, '🔵');
            renderCompareCard('cmp-card-b', data.model_b, '🟣');
        } else {
            alert('Error: ' + (data.error || 'Comparison failed'));
        }
    } catch (err) {
        cmpRun.textContent = 'Run Comparison';
        cmpRun.disabled = false;
        alert('Comparison failed');
        console.error(err);
    }
});

function renderCompareCard(cardId, result, emoji) {
    const a = result.analysis;
    const s = result.severity;
    document.getElementById(cardId).innerHTML = `
        <h4>${emoji} ${a.model_display_name}</h4>
        <div class="cc-metric"><span>Spill Area</span><span class="cc-val">${a.spill_area_km2} km²</span></div>
        <div class="cc-metric"><span>Spills Detected</span><span class="cc-val">${a.num_spills}</span></div>
        <div class="cc-metric"><span>Severity</span><span class="cc-val" style="color:${s.color}">${s.level} (${s.score})</span></div>
        <div class="cc-metric"><span>Confidence</span><span class="cc-val">${a.confidence_pct}%</span></div>
        <div class="cc-metric"><span>Inference Time</span><span class="cc-val">${a.inference_time_ms} ms</span></div>
        <div class="cc-metric"><span>Pipeline Time</span><span class="cc-val">${a.pipeline_time_ms} ms</span></div>
        <div class="cc-metric"><span>Oil Coverage</span><span class="cc-val">${a.oil_coverage_pct}%</span></div>
    `;
}

// --- Temporal Tab ---
const tempFile = document.getElementById('temp-file');
const tempRun = document.getElementById('temp-run');

tempFile.addEventListener('change', () => { tempRun.disabled = !tempFile.files.length; });

tempRun.addEventListener('click', async () => {
    if (!tempFile.files.length) return;
    tempRun.disabled = true;
    tempRun.textContent = 'Analyzing...';

    const formData = new FormData();
    formData.append('file', tempFile.files[0]);

    try {
        const res = await fetch('/api/temporal', { method: 'POST', body: formData });
        const data = await res.json();
        tempRun.textContent = 'Simulate Evolution';
        tempRun.disabled = false;

        if (res.ok && data.success) {
            renderTimeline(data.temporal);
        } else {
            alert('Error: ' + (data.error || 'Temporal analysis failed'));
        }
    } catch (err) {
        tempRun.textContent = 'Simulate Evolution';
        tempRun.disabled = false;
        alert('Temporal analysis failed');
        console.error(err);
    }
});

function renderTimeline(temporal) {
    const bars = document.getElementById('timeline-bars');
    const tl = temporal.timeline;
    const maxArea = Math.max(...tl.map(t => t.area_km2), 0.001);

    bars.innerHTML = '';
    tl.forEach((frame, i) => {
        const pct = (frame.area_km2 / maxArea) * 100;
        const col = document.createElement('div');
        col.className = 't-bar-col';
        col.innerHTML = `
            <div class="t-bar-val">${frame.area_km2.toFixed(3)}</div>
            <div class="t-bar" style="height:${Math.max(pct, 3)}%"></div>
            <div class="t-bar-label">T${i}</div>
        `;
        bars.appendChild(col);
        // Animate bar
        setTimeout(() => { col.querySelector('.t-bar').style.height = Math.max(pct, 3) + '%'; }, i * 100);
    });

    // Summary
    const sum = temporal.summary;
    document.getElementById('temp-summary').style.display = 'grid';
    document.getElementById('temp-growth').innerHTML = `
        <div class="cc-metric"><span>Initial Area</span><span class="cc-val">${sum.initial_area_km2.toFixed(4)} km²</span></div>
        <div class="cc-metric"><span>Peak Area</span><span class="cc-val">${sum.peak_area_km2.toFixed(4)} km²</span></div>
        <div class="cc-metric"><span>Final Area</span><span class="cc-val">${sum.final_area_km2.toFixed(4)} km²</span></div>
        <div class="cc-metric"><span>Avg Growth Rate</span><span class="cc-val">${sum.avg_growth_rate_pct}%</span></div>
    `;
    document.getElementById('temp-drift').innerHTML = `
        <div class="cc-metric"><span>Total Drift</span><span class="cc-val">${sum.total_drift_px.toFixed(1)} px</span></div>
        <div class="cc-metric"><span>Frames</span><span class="cc-val">${sum.num_frames}</span></div>
    `;
}
