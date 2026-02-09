// Configuration
const API_BASE_URL = 'http://127.0.0.1:5000/api';

// State Management
const state = {
    currentQuestion: null,
    questionCount: 0,
    isLoading: false,
    nextQuestionType: 'new' // 'new' or 'followup'
};

// DOM Elements
const welcomeScreen = document.getElementById('welcomeScreen');
const interviewScreen = document.getElementById('interviewScreen');
const summaryScreen = document.getElementById('summaryScreen');
const loadingOverlay = document.getElementById('loadingOverlay');

const startBtn = document.getElementById('startBtn');
const submitBtn = document.getElementById('submitBtn');
const nextBtn = document.getElementById('nextBtn');
const finishBtn = document.getElementById('finishBtn');
const resetBtn = document.getElementById('resetBtn');
const newInterviewBtn = document.getElementById('newInterviewBtn');

const questionText = document.getElementById('questionText');
const questionBadge = document.getElementById('questionBadge');
const answerInput = document.getElementById('answerInput');
const feedbackCard = document.getElementById('feedbackCard');
const feedbackText = document.getElementById('feedbackText');
const scoreDisplay = document.getElementById('scoreDisplay');
const questionCount = document.getElementById('questionCount');

// Event Listeners
startBtn.addEventListener('click', startInterview);
submitBtn.addEventListener('click', submitAnswer);
nextBtn.addEventListener('click', handleNext);
finishBtn.addEventListener('click', showSummary);
resetBtn.addEventListener('click', resetInterview);
newInterviewBtn.addEventListener('click', resetInterview);

// Enable submit on Enter (Ctrl+Enter)
answerInput.addEventListener('keydown', (e) => {
    if (e.ctrlKey && e.key === 'Enter') {
        submitAnswer();
    }
});

// API Functions with credentials for session cookies
async function apiCall(endpoint, method = 'GET', body = null) {
    const options = {
        method,
        headers: {
            'Content-Type': 'application/json',
        },
        credentials: 'include' // Important for session cookies
    };

    if (body) {
        options.body = JSON.stringify(body);
    }

    const response = await fetch(`${API_BASE_URL}${endpoint}`, options);
    const data = await response.json();

    if (!data.success) {
        throw new Error(data.error || 'API request failed');
    }

    return data;
}

// Start Interview
async function startInterview() {
    try {
        setLoading(true);
        const data = await apiCall('/start_interview', 'POST');
        
        state.currentQuestion = data.question;
        state.questionCount = 1;
        
        showScreen('interview');
        displayQuestion(data.question, 'New Question');
        resetBtn.style.display = 'block';
        
    } catch (error) {
        console.error('Error starting interview:', error);
        alert('Failed to start interview. Make sure the backend server is running.');
    } finally {
        setLoading(false);
    }
}

// Submit Answer
async function submitAnswer() {
    const answer = answerInput.value.trim();
    
    if (!answer) {
        alert('Please enter an answer before submitting.');
        return;
    }

    if (!state.currentQuestion) {
        alert('No question available. Please start the interview first.');
        return;
    }

    try {
        setLoading(true);
        submitBtn.disabled = true;

        const data = await apiCall('/submit_answer', 'POST', {
            question: state.currentQuestion,
            answer: answer
        });

        // Display feedback with score
        displayFeedback(data.feedback, data.score);

        // Store the next question but don't display it yet
        state.currentQuestion = data.question;
        
        // Update badge based on type
        if (data.type === 'followup') {
            state.nextQuestionType = 'followup';
        } else {
            state.nextQuestionType = 'new';
            state.questionCount++;
        }

        // Clear answer input
        answerInput.value = '';
        
        // Hide answer textarea and label while viewing feedback
        document.querySelector('.answer-label').style.display = 'none';
        answerInput.style.display = 'none';
        
        // Show next button
        submitBtn.style.display = 'none';
        nextBtn.style.display = 'inline-flex';
        finishBtn.style.display = 'inline-flex';

    } catch (error) {
        console.error('Error submitting answer:', error);
        alert('Failed to submit answer: ' + error.message);
    } finally {
        setLoading(false);
        submitBtn.disabled = false;
    }
}

// Handle Next Question
function handleNext() {
    // Hide feedback
    feedbackCard.style.display = 'none';
    
    // Show answer input and label again
    document.querySelector('.answer-label').style.display = 'block';
    answerInput.style.display = 'block';
    
    // Now display the next question that was stored
    if (state.nextQuestionType === 'followup') {
        displayQuestion(state.currentQuestion, 'Follow-up Question');
        questionBadge.classList.remove('badge-primary');
        questionBadge.classList.add('badge-warning');
    } else {
        displayQuestion(state.currentQuestion, 'New Question');
        questionBadge.classList.remove('badge-warning');
        questionBadge.classList.add('badge-primary');
        questionCount.textContent = `Question ${state.questionCount}`;
    }
    
    // Show submit button, hide next button
    submitBtn.style.display = 'inline-flex';
    nextBtn.style.display = 'none';
    finishBtn.style.display = 'none';
    
    // Scroll to top
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

// Display Question
function displayQuestion(question, badgeText) {
    questionText.textContent = question;
    questionBadge.textContent = badgeText;
    questionCount.textContent = `Question ${state.questionCount}`;
}

// Display Feedback
function displayFeedback(feedback, score) {
    feedbackText.textContent = feedback;
    
    if (score !== undefined) {
        scoreDisplay.textContent = `${score}/10`;
        
        // Color code the score
        if (score >= 8) {
            scoreDisplay.style.background = 'var(--success)';
        } else if (score >= 6) {
            scoreDisplay.style.background = 'var(--primary)';
        } else if (score >= 4) {
            scoreDisplay.style.background = 'var(--warning)';
        } else {
            scoreDisplay.style.background = 'var(--danger)';
        }
    }
    
    feedbackCard.style.display = 'block';
    
    // Scroll to feedback
    feedbackCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// Show Summary
async function showSummary() {
    try {
        setLoading(true);
        const data = await apiCall('/interview_summary', 'GET');
        
        // Update summary stats
        document.getElementById('totalQuestions').textContent = data.total_questions;
        document.getElementById('avgScore').textContent = data.average_score.toFixed(1);
        document.getElementById('performance').textContent = capitalizeFirst(data.performance);
        
        // Color code performance
        const perfElement = document.getElementById('performance');
        if (data.performance === 'excellent') {
            perfElement.style.color = 'var(--success)';
        } else if (data.performance === 'good') {
            perfElement.style.color = 'var(--primary)';
        } else {
            perfElement.style.color = 'var(--warning)';
        }
        
        // Display history
        displayHistory(data.history);
        
        showScreen('summary');
        
    } catch (error) {
        console.error('Error fetching summary:', error);
        alert('Failed to load interview summary.');
    } finally {
        setLoading(false);
    }
}

// Display History
function displayHistory(history) {
    const historyContainer = document.getElementById('historyContainer');
    historyContainer.innerHTML = '';
    
    if (!history || history.length === 0) {
        historyContainer.innerHTML = '<p style="text-align: center; color: var(--text-light);">No questions answered yet.</p>';
        return;
    }
    
    history.forEach((item, index) => {
        const historyItem = document.createElement('div');
        historyItem.className = 'history-item';
        
        const score = item.evaluation?.score || 0;
        
        historyItem.innerHTML = `
            <div class="history-question"><strong>Q${index + 1}:</strong> ${item.question}</div>
            <div class="history-answer"><strong>Your Answer:</strong> ${truncate(item.answer, 200)}</div>
            <div class="history-score">Score: ${score}/10</div>
        `;
        
        historyContainer.appendChild(historyItem);
    });
}

// Reset Interview
async function resetInterview() {
    if (!confirm('Are you sure you want to reset the interview? All progress will be lost.')) {
        return;
    }
    
    try {
        setLoading(true);
        
        // Just call start_interview - it handles reset automatically
        const data = await apiCall('/start_interview', 'POST');
        
        state.currentQuestion = data.question;
        state.questionCount = 1;
        
        answerInput.value = '';
        feedbackCard.style.display = 'none';
        submitBtn.style.display = 'inline-flex';
        nextBtn.style.display = 'none';
        finishBtn.style.display = 'none';
        document.querySelector('.answer-label').style.display = 'block';
        answerInput.style.display = 'block';
        
        showScreen('interview');
        displayQuestion(data.question, 'New Question');
        
    } catch (error) {
        console.error('Error resetting interview:', error);
        alert('Failed to reset interview.');
    } finally {
        setLoading(false);
    }
}

// Screen Management
function showScreen(screen) {
    welcomeScreen.style.display = 'none';
    interviewScreen.style.display = 'none';
    summaryScreen.style.display = 'none';
    
    if (screen === 'welcome') {
        welcomeScreen.style.display = 'block';
        resetBtn.style.display = 'none';
    } else if (screen === 'interview') {
        interviewScreen.style.display = 'block';
        resetBtn.style.display = 'block';
    } else if (screen === 'summary') {
        summaryScreen.style.display = 'block';
        resetBtn.style.display = 'none';
    }
}

// Loading State
function setLoading(loading) {
    state.isLoading = loading;
    loadingOverlay.style.display = loading ? 'flex' : 'none';
}

// Utility Functions
function capitalizeFirst(str) {
    return str.charAt(0).toUpperCase() + str.slice(1).replace('_', ' ');
}

function truncate(str, maxLength) {
    if (str.length <= maxLength) return str;
    return str.substring(0, maxLength) + '...';
}

// Initialize
console.log('AI Interview Assistant initialized');
console.log('Make sure backend is running on http://127.0.0.1:5000');
