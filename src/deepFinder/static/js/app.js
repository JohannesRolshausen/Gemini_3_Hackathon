// Global state
let eventSource = null;
let completedSteps = 0;
let totalSteps = 0;

// DOM elements
const uploadBox = document.getElementById('uploadBox');
const imageInput = document.getElementById('imageInput');
const imagePreview = document.getElementById('imagePreview');
const previewHint = document.getElementById('previewHint');
const uploadContent = document.getElementById('uploadContent');
const userTextInput = document.getElementById('userText');
const analyzeBtn = document.getElementById('analyzeBtn');
const resultSection = document.getElementById('resultSection');
const progressSection = document.getElementById('progressSection');
const toolsSection = document.getElementById('toolsSection');
const resultCard = document.getElementById('resultCard');
const probabilityCircle = document.getElementById('probabilityCircle');
const probabilityValue = document.getElementById('probabilityValue');
const probabilityLabel = document.getElementById('probabilityLabel');
const explanationText = document.getElementById('explanationText');
const progressFill = document.getElementById('progressFill');
const progressText = document.getElementById('progressText');
const currentStep = document.getElementById('currentStep');
const toolsGrid = document.getElementById('toolsGrid');

// Initialize tool cards
const toolNames = {
    'ReverseImageSearch': 'Reverse Image Search',
    'SynthIDDetection': 'SynthID Detection',
    'VisualForensicsAgent': 'Visual Forensics',
    'JudgeSystem': 'Judge System Debate',
    'AIMetadataAnalyzer': 'AI Metadata Analysis'
};

// Setup upload functionality
uploadBox.addEventListener('click', () => imageInput.click());
uploadBox.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadBox.style.borderColor = '#6366f1';
});
uploadBox.addEventListener('dragleave', () => {
    uploadBox.style.borderColor = '';
});
uploadBox.addEventListener('drop', (e) => {
    e.preventDefault();
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        imageInput.files = files;
        handleFileSelect();
    }
});

imageInput.addEventListener('change', handleFileSelect);

function handleFileSelect() {
    if (imageInput.files.length > 0) {
        analyzeBtn.disabled = false;
        const file = imageInput.files[0];
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            imagePreview.style.display = 'block';
            previewHint.style.display = 'block';
            uploadContent.style.display = 'none';
        };
        reader.readAsDataURL(file);
    }
}

// Analyze button handler
analyzeBtn.addEventListener('click', async () => {
    if (!imageInput.files.length) return;

    analyzeBtn.disabled = true;
    analyzeBtn.textContent = 'Analyzing...';

    // Reset UI
    resetUI();

    // Show sections
    resultSection.style.display = 'block';
    progressSection.style.display = 'block';
    toolsSection.style.display = 'block';

    // Create form data
    const formData = new FormData();
    formData.append('image', imageInput.files[0]);
    formData.append('text', userTextInput.value || '');

    try {
        // Start analysis
        const response = await fetch('/api/analyze', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            throw new Error('Failed to start analysis');
        }

        // Connect to SSE stream
        connectToProgressStream();

    } catch (error) {
        console.error('Error:', error);
        showError(error.message);
        analyzeBtn.disabled = false;
        analyzeBtn.textContent = 'Analyze Image';
    }
});

function resetUI() {
    completedSteps = 0;
    totalSteps = 0;
    toolsGrid.innerHTML = '';

    // Initialize tool cards
    Object.keys(toolNames).forEach(toolName => {
        createToolCard(toolName, toolNames[toolName]);
    });

    // Reset result display
    probabilityValue.textContent = '--';
    probabilityLabel.textContent = 'Deepfake Probability';
    explanationText.textContent = 'Analysis in progress...';
    progressFill.style.width = '0%';
    progressText.textContent = '0%';
    currentStep.textContent = 'Waiting to start...';

    // Reset probability circle
    updateProbabilityCircle(null);
}

function createToolCard(toolName, displayName) {
    const card = document.createElement('div');
    card.className = 'tool-card pending';
    card.id = `tool-${toolName}`;
    card.innerHTML = `
        <div class="tool-header">
            <span class="tool-name">${displayName}</span>
            <span class="tool-status pending">Pending</span>
        </div>
        <div class="tool-content" id="tool-content-${toolName}">
            <div class="waiting-message">⏳ Waiting to start...</div>
        </div>
    `;
    toolsGrid.appendChild(card);
}

function updateToolCard(toolName, status, content) {
    const card = document.getElementById(`tool-${toolName}`);
    const statusEl = card.querySelector('.tool-status');
    const contentEl = document.getElementById(`tool-content-${toolName}`);

    card.className = `tool-card ${status}`;
    statusEl.className = `tool-status ${status}`;
    statusEl.textContent = status.charAt(0).toUpperCase() + status.slice(1);

    if (content) {
        // Handle error objects specially
        if (status === 'error' && typeof content === 'object' && content !== null && (content.status_code || content.error_type || content.message)) {
            const formatted = formatError(content);
            contentEl.innerHTML = formatted;
        } else {
            const formatted = formatToolContent(content, toolName);
            // Check if it's HTML (starts with <) or plain text
            if (formatted.trim().startsWith('<')) {
                contentEl.innerHTML = formatted;
            } else {
                contentEl.textContent = formatted;
            }
        }
    }
}

function formatToolContent(content, toolName) {
    // Handle null/undefined
    if (content === null || content === undefined) {
        return '<div class="result-summary"><div class="result-error">⚠️ No results available</div></div>';
    }

    // Handle string content
    if (typeof content === 'string') {
        // If it looks like JSON, try to parse it
        const trimmed = content.trim();
        if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
            try {
                const parsed = JSON.parse(content);
                return formatToolContent(parsed, toolName);
            } catch (e) {
                // Not valid JSON, return as formatted text
                return `<div class="result-summary"><div class="result-analysis"><div class="analysis-text">${escapeHtml(content)}</div></div></div>`;
            }
        }
        // Plain text - format nicely
        return `<div class="result-summary"><div class="result-analysis"><div class="analysis-text">${escapeHtml(content)}</div></div></div>`;
    }

    // Handle object content
    if (typeof content === 'object') {
        return formatToolResultByType(content, toolName);
    }

    // Fallback for other types
    return `<div class="result-summary"><div class="result-analysis"><div class="analysis-text">${escapeHtml(String(content))}</div></div></div>`;
}

function formatToolResultByType(content, toolName) {
    // Format based on tool type and content structure
    switch (toolName) {
        case 'ReverseImageSearch':
            return formatReverseImageSearch(content);
        case 'SynthIDDetection':
            return formatSynthIDDetection(content);
        case 'VisualForensicsAgent':
            return formatVisualForensics(content);
        case 'JudgeSystem':
            return formatJudgeSystem(content);
        case 'AIMetadataAnalyzer':
            return formatAIMetadata(content);
        default:
            // Try to detect structure and format generically
            return formatGenericResult(content);
    }
}

function formatReverseImageSearch(content) {
    if (content.error) {
        // Check if error contains status code
        const statusMatch = content.error.match(/\b(429|503|500|502|504|400|401|403|404|408)\b/);
        if (statusMatch) {
            const statusCode = parseInt(statusMatch[1]);
            return formatError({
                message: content.error,
                status_code: statusCode,
                error_type: 'api_error'
            });
        }
        return `<div class="result-error">⚠️ ${escapeHtml(content.error)}</div>`;
    }

    let html = '<div class="result-summary">';

    if (content.num_results !== undefined) {
        html += `<div class="result-stat">
            <span class="stat-icon">🔍</span>
            <span class="stat-label">Found:</span>
            <span class="stat-value">${content.num_results} similar images</span>
        </div>`;
    }

    if (content.analysis) {
        html += `<div class="result-analysis">
            <div class="analysis-header">📊 Analysis</div>
            <div class="analysis-text">${escapeHtml(content.analysis)}</div>
        </div>`;
    }

    if (content.top_results && Array.isArray(content.top_results) && content.top_results.length > 0) {
        html += '<div class="result-list"><div class="list-header">🔗 Search Results</div><ul class="result-items">';
        content.top_results.forEach((result, idx) => {
            const link = result.link && result.link !== 'No link' ? result.link : null;
            const title = result.title || 'Untitled';
            const source = result.source || 'Unknown source';

            html += `<li class="result-item ${link ? 'clickable' : ''}">`;
            html += `<span class="item-number">${idx + 1}</span>`;
            html += `<div class="item-content">`;
            if (link) {
                html += `<a href="${escapeHtml(link)}" target="_blank" rel="noopener noreferrer" class="item-link">`;
                html += `<div class="item-title">${escapeHtml(title)}</div>`;
                html += `<div class="item-source">${escapeHtml(source)}</div>`;
                html += `</a>`;
            } else {
                html += `<div class="item-title">${escapeHtml(title)}</div>`;
                html += `<div class="item-source">${escapeHtml(source)}</div>`;
            }
            html += `</div>`;
            html += `</li>`;
        });
        html += '</ul></div>';
    }

    html += '</div>';
    return html;
}

function formatSynthIDDetection(content) {
    let html = '<div class="result-summary">';

    const synthidUrl = content.official_checker_url || 'https://deepmind.google/models/synthid/';
    const noteText = content.note || 'Note: This SynthID step is currently a placeholder / unofficial heuristic.';
    const explanationText = content.explanation || '';

    html += `<div class="result-details">
        <div class="details-header">ℹ️ SynthID (placeholder)</div>
        <div class="details-text">${escapeHtml(noteText)}<br/>
            Official checker: <a href="${escapeHtml(synthidUrl)}" target="_blank" rel="noopener noreferrer">${escapeHtml(synthidUrl)}</a>
        </div>
    </div>`;

    if (content && (content.warning || content.status === 'warning')) {
        const warningText = content.warning || 'SynthID check unavailable.';
        html += `<div class="result-details">
            <div class="details-header">⚠️ Warning</div>
            <div class="details-text">${escapeHtml(String(warningText))}</div>
        </div>`;
    }

    if (explanationText) {
        html += `<div class="result-analysis">
            <div class="analysis-header">📌 What it is / why it matters</div>
            <div class="analysis-text">${escapeHtml(explanationText)}</div>
        </div>`;
    }

    const hasWatermark = (content.has_watermark !== undefined)
        ? content.has_watermark
        : (content.synthid_detected !== undefined ? content.synthid_detected : undefined);

    if (hasWatermark !== undefined) {
        const status = hasWatermark ? 'detected' : 'not-detected';
        const icon = hasWatermark ? '🔴' : '🟢';
        const label = hasWatermark ? 'Watermark Detected (unofficial)' : 'No Watermark Found (unofficial)';

        html += `<div class="result-status ${status}">
            <span class="status-icon">${icon}</span>
            <span class="status-label">${label}</span>
        </div>`;
    }

    if (content.confidence !== undefined) {
        const confidencePercent = Math.round(content.confidence * 100);
        html += `<div class="result-stat">
            <span class="stat-icon">📈</span>
            <span class="stat-label">Confidence:</span>
            <span class="stat-value">${confidencePercent}%</span>
        </div>`;
    }

    if (content.method) {
        html += `<div class="result-meta">
            <span class="meta-label">Method:</span>
            <span class="meta-value">${escapeHtml(content.method)}</span>
        </div>`;
    }

    if (content.raw_response) {
        html += `<div class="result-details">
            <div class="details-header">ℹ️ Details</div>
            <div class="details-text">${escapeHtml(content.raw_response)}</div>
        </div>`;
    }

    html += '</div>';
    return html;
}

function formatVisualForensics(content) {
    let html = '<div class="result-summary">';

    if (content.fake_probability !== undefined) {
        // fake_probability is a float between 0.0-1.0, convert to percentage
        // Handle both decimal (0.0-1.0) and percentage (0-100) formats
        let fakeProbValue = typeof content.fake_probability === 'number'
            ? content.fake_probability
            : parseFloat(content.fake_probability) || 0;

        // If value is > 1, assume it's already a percentage, otherwise convert from decimal
        const probability = fakeProbValue > 1 ? Math.round(fakeProbValue) : Math.round(fakeProbValue * 100);
        const level = probability >= 70 ? 'high' : probability >= 40 ? 'medium' : 'low';
        const icon = level === 'high' ? '🔴' : level === 'medium' ? '🟡' : '🟢';
        const label = `Fake Probability: ${probability}%`;

        html += `<div class="result-status ${level === 'high' ? 'detected' : 'not-detected'}">
            <span class="status-icon">${icon}</span>
            <span class="status-label">${label}</span>
        </div>`;
    }

    if (content.reasoning_summary) {
        html += `<div class="result-analysis">
            <div class="analysis-header">💭 Analysis</div>
            <div class="analysis-text">${escapeHtml(content.reasoning_summary)}</div>
        </div>`;
    }

    if (content.flagged_artifacts && Array.isArray(content.flagged_artifacts) && content.flagged_artifacts.length > 0) {
        html += '<div class="result-list"><div class="list-header">⚠️ Flagged Issues</div><ul class="result-items">';
        content.flagged_artifacts.forEach((artifact, idx) => {
            const artifactText = typeof artifact === 'string' ? artifact : JSON.stringify(artifact);
            html += `<li class="result-item warning">
                <span class="item-icon">⚠️</span>
                <div class="item-content">${escapeHtml(artifactText)}</div>
            </li>`;
        });
        html += '</ul></div>';
    }

    html += '</div>';
    return html;
}

function formatJudgeSystem(content) {
    // Check for error patterns in explanation or other fields
    if (content && typeof content === 'object') {
        const explanation = content.explanation || '';
        const explanationStr = String(explanation).toLowerCase();

        // If JudgeSystem produced a structured decision/verdict, treat it as a valid
        // result even when the explanation mentions best-effort parsing.
        const hasStructuredDecision = Boolean(content.decision || content.final_verdict);

        // Check if explanation contains error indicators
        if (!hasStructuredDecision && explanation && (
            explanationStr.includes('failed to') ||
            explanationStr.includes('error') ||
            explanationStr.includes('invalid json') ||
            explanationStr.includes('429') ||
            explanationStr.includes('503') ||
            explanationStr.includes('500')
        )) {
            // Check if it's actually an error (contains status code or error keywords)
            const statusMatch = String(explanation).match(/\b(429|503|500|502|504|400|401|403|404|408)\b/);
            if (statusMatch || explanationStr.includes('error') || explanationStr.includes('failed')) {
                const statusCode = statusMatch ? parseInt(statusMatch[1]) : null;
                return formatError({
                    message: explanation,
                    status_code: statusCode,
                    error_type: 'judge_system_error'
                });
            }
        }
    }

    let html = '<div class="result-summary">';

    if (typeof content === 'string') {
        // Check if string is an error
        if (content.startsWith('Error') || content.includes('429') || content.includes('503')) {
            const statusMatch = content.match(/\b(429|503|500|502|504|400|401|403|404|408)\b/);
            const statusCode = statusMatch ? parseInt(statusMatch[1]) : null;
            return formatError({
                message: content,
                status_code: statusCode,
                error_type: 'judge_system_error'
            });
        }
        html += `<div class="result-analysis">
            <div class="analysis-text">${escapeHtml(content)}</div>
        </div>`;
    } else if (content.debate || content.analysis || content.conclusion || content.explanation || content.final_verdict) {
        // Show summary at the top with conclusion and rounds
        if (content.final_verdict) {
            const verdict = content.final_verdict.toLowerCase();
            const verdictLabel = verdict === 'fake' ? 'Fake' : verdict === 'real' ? 'Real' : 'Inconclusive';
            const rounds = content.rounds_completed || content.rounds || 'Unknown';
            const roundsText = rounds === 1 ? '1 round' : `${rounds} rounds`;

            // Determine status class based on verdict
            let statusClass = 'not-detected'; // default to green
            if (verdict === 'fake') {
                statusClass = 'detected'; // red
            } else if (verdict === 'inconclusive') {
                statusClass = 'inconclusive'; // yellow
            }

            html += `<div class="result-status ${statusClass}">
                <span class="status-icon">${verdict === 'fake' ? '🔴' : verdict === 'real' ? '🟢' : '🟡'}</span>
                <div class="status-content">
                    <div class="status-label">The judge concluded: ${escapeHtml(verdictLabel)}</div>
                    <div class="status-meta">Debate completed in ${roundsText}</div>
                </div>
            </div>`;
        }

        if (content.conclusion) {
            html += `<div class="result-conclusion">
                <div class="conclusion-header">⚖️ Conclusion</div>
                <div class="conclusion-text">${escapeHtml(content.conclusion)}</div>
            </div>`;
        }

        if (content.analysis) {
            html += `<div class="result-analysis">
                <div class="analysis-header">💭 Analysis</div>
                <div class="analysis-text">${escapeHtml(content.analysis)}</div>
            </div>`;
        }

        if (content.debate) {
            html += `<div class="result-details">
                <div class="details-header">🗣️ Debate</div>
                <div class="details-text">${escapeHtml(content.debate)}</div>
            </div>`;
        }

        // Show explanation if available (and not already shown as error)
        // If the judge produced a structured verdict, still show best-effort notes.
        if (content.explanation) {
            html += `<div class="result-analysis">
                <div class="analysis-header">📝 Explanation</div>
                <div class="analysis-text">${escapeHtml(content.explanation)}</div>
            </div>`;
        }
    } else {
        html += formatGenericResult(content);
    }

    html += '</div>';
    return html;
}

function formatAIMetadata(content) {
    // Check for error status
    if (content.status === 'error' || content.error_type) {
        const errorMsg = content.message || content.error || 'Unknown error occurred';
        const statusMatch = errorMsg.match(/\b(429|503|500|502|504|400|401|403|404|408)\b/);
        if (statusMatch) {
            const statusCode = parseInt(statusMatch[1]);
            return formatError({
                message: errorMsg,
                status_code: statusCode,
                error_type: content.error_type || 'metadata_error'
            });
        }
        return `<div class="result-error">⚠️ ${escapeHtml(errorMsg)}</div>`;
    }

    let html = '<div class="result-summary">';
    let hasContent = false;

    // Handle sd_parsers_report (AI generation metadata)
    if (content.sd_parsers_report) {
        const sdReport = content.sd_parsers_report;
        hasContent = true;

        if (sdReport.metadata_found === false) {
            html += `<div class="result-status not-detected">
                <span class="status-icon">🟢</span>
                <div class="status-content">
                    <div class="status-label">No AI Metadata Found</div>
                    <div class="status-meta">This image does not appear to contain AI generation metadata</div>
                </div>
            </div>`;
        } else {
            html += '<div class="result-list"><div class="list-header">🤖 AI Generation Metadata</div><ul class="result-items">';
            if (sdReport.generator) {
                html += `<li class="result-item">
                    <div class="item-content">
                        <div class="item-title">Generator</div>
                        <div class="item-source">${escapeHtml(String(sdReport.generator))}</div>
                    </div>
                </li>`;
            }

            if (sdReport.models && sdReport.models.length > 0) {
                html += `<li class="result-item">
                    <div class="item-content">
                        <div class="item-title">Models</div>
                        <div class="item-source">${escapeHtml(sdReport.models.join(', '))}</div>
                    </div>
                </li>`;
            }

            if (sdReport.prompts) {
                if (sdReport.prompts.positive) {
                    const prompt = sdReport.prompts.positive;
                    const truncatedPrompt = prompt.length > 200 ? prompt.substring(0, 200) + '...' : prompt;
                    html += `<li class="result-item">
                        <div class="item-content">
                            <div class="item-title">Positive Prompt</div>
                            <div class="item-source">${escapeHtml(truncatedPrompt)}</div>
                        </div>
                    </li>`;
                }
                if (sdReport.prompts.negative) {
                    const prompt = sdReport.prompts.negative;
                    const truncatedPrompt = prompt.length > 200 ? prompt.substring(0, 200) + '...' : prompt;
                    html += `<li class="result-item">
                        <div class="item-content">
                            <div class="item-title">Negative Prompt</div>
                            <div class="item-source">${escapeHtml(truncatedPrompt)}</div>
                        </div>
                    </li>`;
                }
            }

            if (sdReport.samplers && sdReport.samplers.length > 0) {
                sdReport.samplers.forEach((sampler, idx) => {
                    const samplerInfo = [];
                    if (sampler.name) samplerInfo.push(`Name: ${sampler.name}`);
                    if (sampler.cfg_scale) samplerInfo.push(`CFG: ${sampler.cfg_scale}`);
                    if (sampler.steps) samplerInfo.push(`Steps: ${sampler.steps}`);
                    if (sampler.seed) samplerInfo.push(`Seed: ${sampler.seed}`);

                    if (samplerInfo.length > 0) {
                        html += `<li class="result-item">
                            <div class="item-content">
                                <div class="item-title">Sampler ${idx + 1}</div>
                                <div class="item-source">${escapeHtml(samplerInfo.join(', '))}</div>
                            </div>
                        </li>`;
                    }
                });
            }
            html += '</ul></div>';
        }
    }

    // Handle file_system_report (file metadata)
    if (content.file_system_report) {
        const fileReport = content.file_system_report;
        hasContent = true;

        html += '<div class="result-list"><div class="list-header">📁 File Metadata</div><ul class="result-items">';

        if (fileReport.image_format) {
            html += `<li class="result-item">
                <div class="item-content">
                    <div class="item-title">Format</div>
                    <div class="item-source">${escapeHtml(String(fileReport.image_format))}</div>
                </div>
            </li>`;
        }

        if (fileReport.image_size) {
            html += `<li class="result-item">
                <div class="item-content">
                    <div class="item-title">Dimensions</div>
                    <div class="item-source">${fileReport.image_size[0]} × ${fileReport.image_size[1]} pixels</div>
                </div>
            </li>`;
        }

        if (fileReport.file_size_bytes) {
            const sizeKB = (fileReport.file_size_bytes / 1024).toFixed(2);
            html += `<li class="result-item">
                <div class="item-content">
                    <div class="item-title">File Size</div>
                    <div class="item-source">${sizeKB} KB</div>
                </div>
            </li>`;
        }

        if (fileReport.exif_data && Object.keys(fileReport.exif_data).length > 0) {
            Object.entries(fileReport.exif_data).forEach(([key, value]) => {
                html += `<li class="result-item">
                    <div class="item-content">
                        <div class="item-title">${escapeHtml(key)}</div>
                        <div class="item-source">${escapeHtml(String(value))}</div>
                    </div>
                </li>`;
            });
        }

        if (fileReport.png_info && Object.keys(fileReport.png_info).length > 0) {
            Object.entries(fileReport.png_info).forEach(([key, value]) => {
                html += `<li class="result-item">
                    <div class="item-content">
                        <div class="item-title">${escapeHtml(key)}</div>
                        <div class="item-source">${escapeHtml(String(value))}</div>
                    </div>
                </li>`;
            });
        }

        html += '</ul></div>';
    }

    // Fallback for old format (metadata key)
    if (!hasContent && content.metadata) {
        hasContent = true;
        html += '<div class="result-list"><div class="list-header">📋 Metadata Found</div><ul class="result-items">';
        Object.entries(content.metadata).forEach(([key, value]) => {
            const displayKey = key.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
            html += `<li class="result-item">
                <div class="item-content">
                    <div class="item-title">${escapeHtml(displayKey)}</div>
                    <div class="item-source">${escapeHtml(String(value))}</div>
                </div>
            </li>`;
        });
        html += '</ul></div>';
    }

    // Show analysis/summary if available
    if (content.analysis || content.summary) {
        hasContent = true;
        html += `<div class="result-analysis">
            <div class="analysis-header">💭 Analysis</div>
            <div class="analysis-text">${escapeHtml(content.analysis || content.summary)}</div>
        </div>`;
    }

    // Show suspicious flag if available
    if (content.suspicious !== undefined) {
        hasContent = true;
        html += `<div class="result-status ${content.suspicious ? 'detected' : 'not-detected'}">
            <span class="status-icon">${content.suspicious ? '🔴' : '🟢'}</span>
            <span class="status-label">${content.suspicious ? 'Suspicious Metadata' : 'Normal Metadata'}</span>
        </div>`;
    }

    // If no content at all, show a message
    if (!hasContent) {
        html += '<div class="result-analysis">';
        html += '<div class="analysis-header">📋 Metadata Analysis</div>';
        html += '<div class="analysis-text">No metadata information available. The analysis completed successfully but found no extractable metadata.</div>';
        html += '</div>';
    }

    html += '</div>';
    return html;
}

function formatGenericResult(content) {
    // Check for error indicators
    if (content.error || content.status === 'error' || content.error_type) {
        const errorMsg = content.error || content.message || 'Unknown error occurred';
        const statusMatch = String(errorMsg).match(/\b(429|503|500|502|504|400|401|403|404|408)\b/);
        if (statusMatch) {
            const statusCode = parseInt(statusMatch[1]);
            return formatError({
                message: errorMsg,
                status_code: statusCode,
                error_type: content.error_type || 'unknown_error'
            });
        }
        return `<div class="result-error">⚠️ ${escapeHtml(String(errorMsg))}</div>`;
    }

    let html = '<div class="result-summary">';

    // Handle common patterns
    if (content.message || content.summary || content.result) {
        const text = content.message || content.summary || content.result;
        html += `<div class="result-analysis">
            <div class="analysis-text">${escapeHtml(String(text))}</div>
        </div>`;
    }

    // Display key-value pairs in a readable format
    const keys = Object.keys(content).filter(k =>
        k !== 'message' && k !== 'summary' && k !== 'result' &&
        content[k] !== null && content[k] !== undefined
    );

    if (keys.length > 0) {
        html += '<div class="result-list"><ul class="result-items">';
        keys.forEach(key => {
            const value = content[key];
            const displayKey = key.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
            let displayValue = value;

            if (typeof value === 'object') {
                displayValue = JSON.stringify(value, null, 2);
            } else {
                displayValue = String(value);
            }

            html += `<li class="result-item">
                <div class="item-content">
                    <div class="item-title">${escapeHtml(displayKey)}</div>
                    <div class="item-source">${escapeHtml(displayValue)}</div>
                </div>
            </li>`;
        });
        html += '</ul></div>';
    }

    html += '</div>';
    return html;
}

function formatError(errorData) {
    let html = '<div class="result-error-detailed">';

    const message = errorData.message || 'An error occurred';
    const statusCode = errorData.status_code;
    const errorType = errorData.error_type;
    const details = errorData.details || {};

    // Status code badge (most prominent)
    if (statusCode) {
        const statusMessages = {
            429: "Rate Limit Exceeded",
            503: "Service Unavailable",
            500: "Internal Server Error",
            502: "Bad Gateway",
            504: "Gateway Timeout",
            400: "Bad Request",
            401: "Unauthorized",
            403: "Forbidden",
            404: "Not Found",
            408: "Request Timeout"
        };

        const statusLabel = statusMessages[statusCode] || `HTTP ${statusCode} Error`;
        const isCritical = statusCode >= 500 || statusCode === 429 || statusCode === 503;

        html += `<div class="error-status-badge ${isCritical ? 'critical' : 'warning'}">
            <span class="status-code">${statusCode}</span>
            <span class="status-label">${statusLabel}</span>
        </div>`;

        // Show user-friendly message if available
        if (details.status_message) {
            html += `<div class="error-message-friendly">${escapeHtml(details.status_message)}</div>`;
        }
    }

    // Error type badge - only show for specific, meaningful error types
    // Hide generic exception types like "Exception", "ValueError", etc. to keep display consistent
    const genericErrorTypes = ['exception', 'unknown', 'valueerror', 'typeerror', 'runtimeerror', 'attributeerror'];
    if (errorType && !genericErrorTypes.includes(errorType.toLowerCase())) {
        html += `<div class="error-type-badge">
            <span class="error-type-label">Error Type:</span>
            <span class="error-type-value">${escapeHtml(errorType)}</span>
        </div>`;
    }

    // Main error message
    html += `<div class="error-message-main">
        <div class="error-message-header">⚠️ Error Details</div>
        <div class="error-message-text">${escapeHtml(message)}</div>
    </div>`;

    // Additional details
    if (Object.keys(details).length > 0) {
        const detailKeys = Object.keys(details).filter(k => k !== 'status_code' && k !== 'status_message');
        if (detailKeys.length > 0) {
            html += '<div class="error-details">';
            html += '<div class="error-details-header">ℹ️ Additional Information</div>';
            html += '<ul class="error-details-list">';
            detailKeys.forEach(key => {
                const value = details[key];
                const displayKey = key.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
                html += `<li class="error-detail-item">
                    <span class="detail-key">${escapeHtml(displayKey)}:</span>
                    <span class="detail-value">${escapeHtml(String(value))}</span>
                </li>`;
            });
            html += '</ul></div>';
        }
    }

    html += '</div>';
    return html;
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function connectToProgressStream() {
    if (eventSource) {
        eventSource.close();
    }

    eventSource = new EventSource('/api/progress');

    eventSource.onmessage = (event) => {
        try {
            const data = JSON.parse(event.data);
            handleProgressUpdate(data);
        } catch (error) {
            console.error('Error parsing progress update:', error);
        }
    };

    eventSource.onerror = (error) => {
        console.error('SSE error:', error);
        // Don't close on error, let it reconnect
    };
}

function handleProgressUpdate(update) {
    const { type, data } = update;

    switch (type) {
        case 'start':
            totalSteps = data.total_steps || 0;
            currentStep.textContent = 'Pipeline started';
            break;

        case 'step_start':
            updateToolCard(data.step, 'running', 'Running analysis...');
            currentStep.textContent = `Running: ${data.display_name}...`;
            break;

        case 'step_complete':
            updateToolCard(data.step, 'complete', data.result?.content);
            completedSteps++;
            updateProgress();
            break;

        case 'step_error':
            updateToolCard(data.step, 'error', {
                message: data.error,
                error_type: data.error_type,
                status_code: data.status_code,
                details: data.details
            });
            completedSteps++;
            updateProgress();
            break;

        case 'final_analysis_start':
            currentStep.textContent = 'Performing final analysis...';
            break;

        case 'final_result':
            displayFinalResult(data);
            break;

        case 'complete':
            currentStep.textContent = 'Analysis completed!';
            analyzeBtn.disabled = false;
            analyzeBtn.textContent = 'Analyze Image';
            if (eventSource) {
                eventSource.close();
                eventSource = null;
            }
            break;

        case 'error':
            showError(data.error);
            analyzeBtn.disabled = false;
            analyzeBtn.textContent = 'Analyze Image';
            if (eventSource) {
                eventSource.close();
                eventSource = null;
            }
            break;
    }
}

function updateProgress() {
    if (totalSteps > 0) {
        const percentage = Math.round((completedSteps / totalSteps) * 100);
        progressFill.style.width = `${percentage}%`;
        progressText.textContent = `${percentage}%`;
    }
}

function displayFinalResult(data) {
    let probability = data.probability_score;
    let explanation = data.explanation || 'No explanation provided.';

    // Try to extract probability and explanation from JSON if explanation is a JSON string
    if (data.raw_output || (explanation && explanation.trim().startsWith('{'))) {
        try {
            // Try to parse as JSON
            const parsed = typeof explanation === 'string' ? JSON.parse(explanation) : explanation;
            if (parsed && typeof parsed === 'object') {
                // Extract probability if not already set
                if ((probability === null || probability === undefined) && parsed.probability_score !== undefined) {
                    probability = parsed.probability_score;
                }
                // Extract explanation if it's in the parsed object
                if (parsed.explanation) {
                    explanation = parsed.explanation;
                } else if (typeof parsed === 'object' && !parsed.probability_score) {
                    // If it's an object but no explanation field, try to format it nicely
                    explanation = formatExplanationFromObject(parsed);
                }
            }
        } catch (e) {
            // If parsing fails, try to extract probability from text
            if (probability === null || probability === undefined) {
                const probMatch = explanation.match(/probability[_\s]*score[:\s]*(\d+)/i);
                if (probMatch) {
                    probability = parseInt(probMatch[1]);
                }
            }
            // Clean up the explanation - remove JSON artifacts
            explanation = cleanExplanationText(explanation);
        }
    }

    // Update probability display
    if (probability !== null && probability !== undefined) {
        probabilityValue.textContent = probability;
        updateProbabilityCircle(probability);

        // Update label based on probability
        if (probability >= 70) {
            probabilityLabel.textContent = 'High Deepfake Probability';
        } else if (probability >= 40) {
            probabilityLabel.textContent = 'Moderate Deepfake Probability';
        } else {
            probabilityLabel.textContent = 'Low Deepfake Probability';
        }
    } else {
        probabilityValue.textContent = 'N/A';
        probabilityLabel.textContent = 'Unable to determine';
    }

    // Update explanation - format it nicely
    explanationText.textContent = formatExplanationForDisplay(explanation);

    // Update progress to 100%
    progressFill.style.width = '100%';
    progressText.textContent = '100%';
    currentStep.textContent = 'Final analysis complete!';
}

function formatExplanationFromObject(obj) {
    // Convert object to readable text
    if (obj.explanation) return obj.explanation;
    if (obj.reasoning) return obj.reasoning;
    if (obj.summary) return obj.summary;
    // Fallback: format key-value pairs
    return Object.entries(obj)
        .filter(([k, v]) => k !== 'probability_score' && v !== null && v !== undefined)
        .map(([k, v]) => `${k.replace(/_/g, ' ')}: ${v}`)
        .join('\n');
}

function cleanExplanationText(text) {
    if (!text || typeof text !== 'string') return text;

    // Remove JSON markdown code blocks
    text = text.replace(/```json\s*/g, '').replace(/```\s*/g, '');

    // Try to extract just the explanation part if it's mixed with JSON
    const jsonMatch = text.match(/"explanation"\s*:\s*"([^"]+)"/);
    if (jsonMatch) {
        return jsonMatch[1].replace(/\\n/g, '\n').replace(/\\"/g, '"');
    }

    // Remove common JSON structure artifacts
    text = text.replace(/\{\s*"probability_score"\s*:\s*\d+\s*,?\s*/g, '');
    text = text.replace(/\s*"explanation"\s*:\s*"?/g, '');
    text = text.replace(/"?\s*\}/g, '');

    return text.trim();
}

function formatExplanationForDisplay(text) {
    if (!text || typeof text !== 'string') return text || 'No explanation provided.';

    // Clean up the text
    text = cleanExplanationText(text);

    // If it looks like it might still be JSON, try one more time to parse
    if (text.trim().startsWith('{')) {
        try {
            const parsed = JSON.parse(text);
            if (parsed.explanation) {
                return parsed.explanation;
            }
            return formatExplanationFromObject(parsed);
        } catch (e) {
            // If parsing fails, just return cleaned text
        }
    }

    return text;
}

function updateProbabilityCircle(probability) {
    if (probability === null || probability === undefined) {
        probabilityCircle.style.background = 'conic-gradient(from 0deg, #334155 0%, #334155 100%)';
        return;
    }

    // Calculate gradient based on probability
    // 0-30: green (real), 30-70: yellow (uncertain), 70-100: red (fake)
    let color1, color2, color3;

    if (probability < 30) {
        color1 = '#10b981'; // green
        color2 = '#10b981';
        color3 = '#10b981';
    } else if (probability < 70) {
        color1 = '#f59e0b'; // yellow
        color2 = '#f59e0b';
        color3 = '#f59e0b';
    } else {
        color1 = '#ef4444'; // red
        color2 = '#ef4444';
        color3 = '#ef4444';
    }

    // Create gradient based on percentage
    const percentage = probability;
    const angle = (percentage / 100) * 360;

    probabilityCircle.style.background = `conic-gradient(from 0deg, ${color1} 0%, ${color2} ${angle}deg, #334155 ${angle}deg, #334155 100%)`;
}

function showError(message) {
    currentStep.textContent = `Error: ${message}`;
    currentStep.style.color = '#ef4444';
}

