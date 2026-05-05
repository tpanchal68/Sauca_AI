// static/script.js

let currentTableName = null; // Renamed to accurately reflect the DB table name
let structuredRulesData = null;
const UPLOAD_ENDPOINT = '/agent/upload'; // New endpoint for file upload
const PROMPT_ENDPOINT = '/agent/prompt'; // For sending text prompts
const INITIATE_ENDPOINT = '/agent/initiate'; // For executing rules
const STATUS_ENDPOINT = '/agent/status/';
const csrfToken = window.csrfToken;

document.addEventListener('DOMContentLoaded', () => {
    // FIX: Check for element existence before adding listeners to prevent TypeError on other pages.

    const dataFile = document.getElementById('data-file');
    if (dataFile) {
        dataFile.addEventListener('change', uploadFile);
    }

    const executePipelineButton = document.getElementById('execute-pipeline');
    if (executePipelineButton) {
        executePipelineButton.addEventListener('click', executePipeline);
    }

    const userInput = document.getElementById('user-input');
    if (userInput) {
        userInput.addEventListener('keypress', function(e) {
            if (e.key === 'Enter') {
                sendMessage();
            }
        });
    }
});

function appendMessage(sender, message, className = null) {
    const chatWindow = document.getElementById('chat-window');
    const msgDiv = document.createElement('div');

    msgDiv.className = sender === 'user' ? 'user-message' : 'agent-message';

    const bubbleSpan = document.createElement('span');
    bubbleSpan.className = sender === 'user' ? 'user-bubble' : 'agent-bubble';
    if (className) {
        bubbleSpan.classList.add(className);
    }

    // Use innerHTML for formatting (like line breaks and bolding)
    bubbleSpan.innerHTML = message.replace(/\n/g, '<br>');

    msgDiv.appendChild(bubbleSpan);
    chatWindow.appendChild(msgDiv);
    chatWindow.scrollTop = chatWindow.scrollHeight;
}

// Function to handle file upload
async function uploadFile(event) {
    const fileInput = event.target;
    const file = fileInput.files[0];

    if (!file) {
        return;
    }

    appendMessage('user', `Uploading file: ${file.name}`);

    const formData = new FormData();
    formData.append('file', file);
    console.log("csrfToken: ", csrfToken);

    try {
        const response = await fetch(UPLOAD_ENDPOINT, {
            method: 'POST',
            headers: {
                'X-CSRF-TOKEN': csrfToken // Or 'X-CSRFToken' depending on your backend
            },
            body: formData, // No Content-Type header needed; fetch sets it automatically with boundary for FormData
        });

        const data = await response.json();

        if (response.ok) {
            appendMessage('agent', data.message);
            // CRITICAL: Update the currentTableName from the response
            if (data.table_name) {
                currentTableName = data.table_name;
                console.log(`Current data table set to: ${currentTableName}`);
            }

            // After a successful upload, automatically send a command to get the summary
            // This replicates the LLM behavior from the mock response
            sendMessage(`show summary`);

        } else {
            appendMessage('agent', `❌ Upload Failed: ${data.message}`);
        }

    } catch (error) {
        console.error('Upload Error:', error);
        appendMessage('agent', 'An unexpected error occurred during file upload.');
    } finally {
        // Clear the file input so the 'change' event fires again if the user selects the same file
        fileInput.value = '';
    }
}


// Function to send user messages/commands
async function sendMessage() {
    const inputElement = document.getElementById('user-input');
    const userPrompt = inputElement.value.trim();

    if (!userPrompt) return;

    appendMessage('user', userPrompt);
    inputElement.value = ''; // Clear input only for manual sends

    document.getElementById('review-container').style.display = 'none';

    // Check if the user is trying to summarize/clean without uploading data
    if (!currentTableName && !userPrompt.toLowerCase().includes('upload') && !userPrompt.toLowerCase().includes('file')) {
        appendMessage('agent', '❌ Please upload a file first to initialize the data context.');
        return;
    }

    try {
        const response = await fetch(PROMPT_ENDPOINT, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'X-CSRF-TOKEN': csrfToken },
            body: JSON.stringify({
                prompt: userPrompt,
                table_name: currentTableName // Pass the current table name context
            }),
        });

        const data = await response.json();
        // console.log(JSON.stringify(data, null, 2));

        if (response.ok) {
            if (data.response_type === 'pipeline_review') {
                structuredRulesData = data;
                displayReviewPanel(data);
            } else {
                // This handles simple string messages (summary, status updates, errors)
                appendMessage('agent', data.message);
            }
        } else {
            // This catches non-200 responses
            appendMessage('agent', `Error: ${data.message}`);
        }

    } catch (error) {
        console.error('Prompt Error:', error);
        appendMessage('agent', 'An unexpected error occurred while processing your request.');
    }
}


// Display the structured rules for user review (Remains the same)
function displayReviewPanel(data) {
    console.log("Setting up displayReviewPanel");
    const reviewContainer = document.getElementById('review-container');
    const reviewRules = document.getElementById('review-rules');
    const reviewAnalysis = document.getElementById('review-analysis');

    console.log(JSON.stringify(data, null, 2));
    reviewAnalysis.textContent = data.analysis;

    const formattedRules = JSON.stringify(data.rules, null, 2);
    console.log('formattedRules: ', formattedRules);
    reviewRules.textContent = formattedRules;

    reviewContainer.style.display = 'block';

    reviewContainer.scrollIntoView({ behavior: 'smooth', block: 'start' });
}


// Function to handle pipeline execution
async function executePipeline() {
    const reviewContainer = document.getElementById('review-container');
    if (!structuredRulesData) {
        appendMessage('agent', 'Error: No rules are currently set for execution.');
        return;
    }

    reviewContainer.style.display = 'none';

    appendMessage('user', 'Executing pipeline based on reviewed rules...');

    // 泊 Ensure the correct table_name is sent for execution 泊
    const executionData = {
        rules: structuredRulesData.rules,
        analysis_type: structuredRulesData.analysis,
        table_name: currentTableName // CRITICAL: Use currentTableName
    };

    try {
        const response = await fetch(INITIATE_ENDPOINT, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'X-CSRF-TOKEN': csrfToken },
            body: JSON.stringify(executionData),
        });

        const data = await response.json();

        if (response.ok && data.response_type === 'pipeline_initiated') {
            appendMessage('agent', data.message);
            // Auto-suggest checking status after initiation
            setTimeout(() => {
                const pipelineIdMatch = data.message.match(/Job ID: (\w+)/);
                if (pipelineIdMatch && pipelineIdMatch[1]) {
                    appendMessage('agent', `You can check the status anytime with: \`check status ${pipelineIdMatch[1]}\``);
                }
            }, 500);

        } else if (response.ok) {
            appendMessage('agent', data.message);
        } else {
            appendMessage('agent', `Execution Failed: ${data.message}`);
        }

    } catch (error) {
        console.error('Execution Error:', error);
        appendMessage('agent', 'An unexpected error occurred during pipeline execution.');
    } finally {
        structuredRulesData = null;
    }
}
