let currentMode = 'eye';

const uploadArea = document.getElementById('uploadArea');
const imageInput = document.getElementById('imageInput');
const previewContainer = document.getElementById('previewContainer');
const imagePreview = document.getElementById('imagePreview');
const analyzeBtn = document.getElementById('analyzeBtn');
const loading = document.getElementById('loading');
const result = document.getElementById('result');
const mainTitle = document.getElementById('mainTitle');
const mainSubtitle = document.getElementById('mainSubtitle');
const uploadIcon = document.getElementById('uploadIcon');
const uploadText = document.getElementById('uploadText');
const eyeModeBtn = document.getElementById('eyeModeBtn');
const historyModeBtn = document.getElementById('historyModeBtn');
const historySection = document.getElementById('historySection');
const historyList = document.getElementById('historyList');

function switchMode(mode) {
    currentMode = mode;

    eyeModeBtn.classList.toggle('active', mode === 'eye');
    if (historyModeBtn) historyModeBtn.classList.toggle('active', mode === 'history');

    const root = document.querySelector(':root');
    if (mode === 'eye') {
        root.style.setProperty('--theme-primary', 'var(--primary-eye)');
        root.style.setProperty('--theme-secondary', 'var(--secondary-eye)');
        root.style.setProperty('--theme-accent', 'var(--accent-eye)');
        mainTitle.innerHTML = '<i class="fas fa-eye"></i> Eye Disease Detection AI';
        mainSubtitle.innerText = 'Upload a retinal fundus image for disease screening';
        uploadIcon.className = 'fas fa-cloud-upload-alt upload-icon';
        analyzeBtn.innerText = 'Analyze Eye Image';
        uploadArea.style.display = 'flex';
        analyzeBtn.style.display = 'block';
    } else if (mode === 'history') {
        root.style.setProperty('--theme-primary', '#1e293b');
        root.style.setProperty('--theme-secondary', '#334155');
        root.style.setProperty('--theme-accent', '#94a3b8');
        mainTitle.innerHTML = '<i class="fas fa-history"></i> Analysis History';
        mainSubtitle.innerText = 'View your past diagnostic records';
        fetchHistory();
        uploadArea.style.display = 'none';
        analyzeBtn.style.display = 'none';
    }

    if (historySection) historySection.classList.toggle('hidden', mode !== 'history');

    resetUIPartial();
}

function resetUIPartial() {
    previewContainer.style.display = 'none';
    imagePreview.src = '';
    imageInput.value = '';
    analyzeBtn.disabled = true;
    result.classList.add('hidden');
    result.innerHTML = '';
}

async function fetchHistory() {
    try {
        historyList.innerHTML = '<p style="color: var(--text-secondary); text-align: center;">Loading history records...</p>';
        const response = await fetch("http://127.0.0.1:8001/history");
        const data = await response.json();

        if (data.length === 0) {
            historyList.innerHTML = '<p style="color: var(--text-secondary); text-align: center;">No history found yet.</p>';
            return;
        }

        historyList.innerHTML = data.map(item => {
            const date = new Date(item.timestamp).toLocaleString();
            let resultText = "";
            if (item.mode === 'eye') {
                resultText = `Status: ${getDiseaseFullName(item.result.status)}`;
            } else {
                // Legacy support for other modes if they exist in DB
                resultText = `Result: ${item.result.status}`;
            }

            return `
                <div class="history-item">
                    <div class="history-header">
                        <span class="history-mode">${item.mode} Analysis</span>
                        <span class="history-time">${date}</span>
                    </div>
                    <div class="history-result-line">
                        <strong>${resultText}</strong><br>
                    </div>
                </div>
            `;
        }).join('');
    } catch (error) {
        historyList.innerHTML = '<p style="color: #ef4444; text-align: center;">Error connecting to database.</p>';
    }
}

uploadArea.addEventListener('click', () => imageInput.click());
imageInput.addEventListener('change', function () { handleFile(this.files[0]); });

function handleFile(file) {
    if (file) {
        const reader = new FileReader();
        reader.onload = function (e) {
            imagePreview.src = e.target.result;
            previewContainer.style.display = 'block';
            uploadArea.style.display = 'none';
            analyzeBtn.disabled = false;
            result.classList.add('hidden');
        }
        reader.readAsDataURL(file);
    }
}

async function exportCSV() {
    window.location.href = "http://127.0.0.1:8001/export-history";
}

async function uploadImage() {
    loading.classList.remove('hidden');
    result.classList.add('hidden');
    analyzeBtn.disabled = true;

    try {
        let endpoint = "http://127.0.0.1:8001/analyze-eye";
        let body = null;

        const file = imageInput.files[0];
        if (!file) return;

        const formData = new FormData();
        formData.append("file", file);
        body = formData;

        const response = await fetch(endpoint, { method: "POST", body: body });
        const data = await response.json();

        if (data.error) {
            alert("Error: " + data.error);
            loading.classList.add('hidden');
            analyzeBtn.disabled = false;
            return;
        }

        displayResults(data);
    } catch (error) {
        alert("Failed to connect to the server.");
        loading.classList.add('hidden');
        analyzeBtn.disabled = false;
    }
}

function getDiseaseFullName(abbreviation) {
    if (!abbreviation) return '';
    // Normalize to upper case for matching
    const cleanAbbr = abbreviation.toString().toUpperCase().trim();

    const diseaseNames = {
        // New Dataset Classes
        'CATARACT': 'Cataract',
        'DIABETIC_RETINOPATHY': 'Diabetic Retinopathy',
        'GLAUCOMA': 'Glaucoma',
        'NORMAL': 'Normal',

        // Mapped Codes
        'CT': 'Cataract',
        'GL': 'Glaucoma',

        // Legacy/Abbreviated Codes (kept for safety)
        'DR': 'Diabetic Retinopathy',
        'MH': 'Macular Hole',
        'ODC': 'Optic Disc Cupping',
        'TSLN': 'Tessellation',
        'DN': 'Drusen',
        'MYA': 'Myopia (High Myopia)',
        'ARMD': 'Age-Related Macular Degeneration',
        'BRVO': 'Branch Retinal Vein Occlusion',
        'ODP': 'Optic Disc Pallor',
        'ODE': 'Optic Disc Edema',
        'RVO': 'Retinal Vein Occlusion'
    };
    return diseaseNames[cleanAbbr] || abbreviation;
}

function displayResults(data) {
    loading.classList.add('hidden');
    result.classList.remove('hidden');
    analyzeBtn.disabled = false;

    const risk = data.vision_risk_level || data.risk_level;
    const statusText = data.status;
    const normalizedStatus = String(statusText).toUpperCase();

    const isNormal = ['NORMAL'].includes(normalizedStatus);
    let color = isNormal ? '#22c55e' : '#ef4444';
    let predictionHtml = "";
    if (data.predictions) {
        const sorted = Object.entries(data.predictions)
            .filter(([k]) => k !== 'heatmap') // Filter out the heatmap data
            .sort(([, a], [, b]) => b - a);

        if (sorted.length > 0 && sorted[0][1] > 0.01) {
            const [topLabel, topProb] = sorted[0];
            const confidence = (topProb * 100).toFixed(1);
            const fullName = getDiseaseFullName(topLabel);

            predictionHtml = `
                <div style="margin-top: 20px; text-align: center; padding: 15px; background: rgba(255,255,255,0.05); border-radius: 12px;">
                    <div style="font-size: 1.3rem; color: var(--theme-accent); font-weight: 600;">${fullName}</div>
                    <div style="margin-top: 8px; font-size: 0.9rem; color: var(--text-secondary);">Confidence: ${confidence}%</div>
                </div>`;
        }
    }

    let heatmapHtml = "";
    if (data.predictions && data.predictions.heatmap) {
        heatmapHtml = `
            <div style="margin-top: 30px; text-align: left;">
                <div style="font-family: 'Outfit', sans-serif; font-size: 1.1rem; color: var(--theme-accent); margin-bottom: 12px; display: flex; align-items: center; gap: 8px;">
                    <i class="fas fa-microscope"></i> AI Diagnostic Heatmap
                </div>
                <div style="position: relative; border-radius: 20px; overflow: hidden; border: 1px solid var(--glass-border); box-shadow: 0 8px 32px rgba(0,0,0,0.3);">
                    <img src="data:image/jpeg;base64,${data.predictions.heatmap}" style="width: 100%; display: block;" id="heatmapImage">
                    <div style="position: absolute; bottom: 12px; right: 12px; background: rgba(0,0,0,0.6); backdrop-filter: blur(4px); padding: 5px 12px; border-radius: 10px; font-size: 11px; color: #fff; border: 1px solid rgba(255,255,255,0.1);">
                        Hotspots indicate focus areas
                    </div>
                </div>
                <p style="font-size: 0.85rem; color: var(--text-secondary); margin-top: 10px; line-height: 1.5; font-style: italic;">
                    The heatmap overlay highlights clinical features identified by the AI as significant for this diagnosis.
                </p>
            </div>`;
    }

    result.innerHTML = `
        <div style="text-align: center;">
            <div style="font-size: 2rem; color: ${color}; font-weight: 900; letter-spacing: 1px;">${statusText}</div>
            <div class="risk-level risk-${risk}">OVERALL RISK: ${risk}</div>
            ${predictionHtml}
            ${heatmapHtml}
            <div id="aiSuggestions" class="ai-suggestions-container">
                <div class="ai-loading"><i class="fas fa-brain fa-pulse"></i> Generating AI health suggestions...</div>
            </div>
            <button onclick="newScan()" style="margin-top: 30px; background: rgba(255,255,255,0.1); border: 1px solid var(--glass-border); color: #fff; padding: 12px 24px; border-radius: 12px; cursor: pointer; font-weight: 600; width: auto; display: inline-flex; align-items: center; gap: 8px; transition: all 0.3s ease;">
                <i class="fas fa-redo"></i> New Scan / Re-upload
            </button>
        </div>`;

    // Fetch AI suggestions
    fetchAISuggestions('eye', statusText, risk, data.predictions, null);
}

function newScan() {
    // Smooth scroll to top
    window.scrollTo({ top: 0, behavior: 'smooth' });

    // Reset UI state
    previewContainer.style.display = 'none';
    imagePreview.src = '';
    imageInput.value = '';
    analyzeBtn.disabled = true;
    result.classList.add('hidden');
    result.innerHTML = '';

    // Show upload area again
    uploadArea.style.display = 'flex';
}

async function fetchAISuggestions(mode, status, riskLevel, predictions, metrics) {
    const aiContainer = document.getElementById('aiSuggestions');

    try {
        const response = await fetch("http://127.0.0.1:8001/get-ai-suggestions", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                mode: mode,
                status: status,
                risk_level: riskLevel,
                predictions: predictions,
                metrics: metrics
            })
        });

        const data = await response.json();

        if (data.suggestion) {
            // Format the suggestion text with proper line breaks
            const formattedSuggestion = data.suggestion
                .replace(/\n/g, '<br>')
                .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
                .replace(/\*(.*?)\*/g, '<em>$1</em>');

            aiContainer.innerHTML = `
                <div class="ai-suggestions-header">
                    <i class="fas fa-robot"></i> AI Health Suggestions
                </div>
                <div class="ai-suggestions-content">
                    ${formattedSuggestion}
                </div>
            `;
        } else {
            aiContainer.innerHTML = '';
        }
    } catch (error) {
        console.error('Failed to fetch AI suggestions:', error);
        aiContainer.innerHTML = `
            <div class="ai-suggestions-header">
                <i class="fas fa-robot"></i> AI Health Suggestions
            </div>
            <div class="ai-suggestions-content">
                Unable to generate AI suggestions at this time. Please consult a healthcare professional for personalized advice.
            </div>
        `;
    }
}

