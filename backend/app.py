from flask import Flask, jsonify, request, session
from flask_cors import CORS
from raptor_rag.llm.llm_client import LLMClient
from raptor_rag.retriever.raptor_retriever import RAPTORRetriever
from raptor_rag.tree.raptor_tree import RAPTORTree
from raptor_rag.embeddings.embedder import Embedder
from interviewer import InterviewEngine
import os
import uuid
import secrets

app = Flask(__name__)
app.config['SECRET_KEY'] = secrets.token_hex(32)
CORS(app, supports_credentials=True)

# Initialize components (shared across all sessions)
raptor_tree = None
llm_client = None
embedder = None
retriever = None

# Session storage - each session gets its own interview engine
interview_sessions = {}

def initialize_components():
    """Lazy initialization of shared components"""
    global raptor_tree, llm_client, embedder, retriever
    if raptor_tree is None:
        print("Initializing shared components...")
        
        # Initialize LLM client
        llm_client = LLMClient()
        
        # Initialize embedder
        embedder = Embedder(llm_client)
        
        # Initialize and load pre-built RAPTOR tree
        raptor_tree = RAPTORTree(llm_client)
        tree_path = os.path.join(os.path.dirname(__file__), 'raptor_rag', 'data', 'processed_docs', 'raptor_tree.pkl')
        raptor_tree.load_tree(tree_path)
        
        # Initialize retriever with the loaded tree
        retriever = RAPTORRetriever(raptor_tree, embedder)
        
        print("✓ All shared components initialized successfully")

def get_or_create_session():
    """Get existing session ID or create a new one"""
    if 'session_id' not in session:
        session['session_id'] = str(uuid.uuid4())
        print(f"Created new session: {session['session_id']}")
    return session['session_id']

def get_interview_engine():
    """Get or create interview engine for current session"""
    initialize_components()
    session_id = get_or_create_session()
    
    if session_id not in interview_sessions:
        # Create new interview engine for this session
        interview_sessions[session_id] = InterviewEngine(raptor_tree, llm_client, retriever)
        print(f"Created new interview engine for session: {session_id}")
    
    return interview_sessions[session_id]

@app.route('/api/hello', methods=['GET'])
def hello_world():
    return jsonify(message="Hello, World!")

@app.route('/api/start_interview', methods=['POST'])
def start_interview():
    """Start a new interview session (or reset existing one)"""
    try:
        session_id = get_or_create_session()
        
        # If session exists, delete it to start fresh
        if session_id in interview_sessions:
            del interview_sessions[session_id]
            print(f"Reset existing session: {session_id}")
        
        # Create fresh interview engine
        engine = get_interview_engine()
        question = engine.start_interview()
        
        return jsonify({
            'success': True,
            'question': question,
            'session_id': session.get('session_id')
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/submit_answer', methods=['POST'])
def submit_answer():
    """Submit an answer and get next question or feedback"""
    try:
        engine = get_interview_engine()
        
        data = request.get_json()
        question = data.get('question')
        answer = data.get('answer')
        
        if not question or not answer:
            return jsonify({
                'success': False,
                'error': 'Question and answer are required'
            }), 400
        
        # Get evaluation and next question
        result = engine.submit_answer(question, answer)
        
        return jsonify({
            'success': True,
            **result
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/interview_summary', methods=['GET'])
def interview_summary():
    """Get interview performance summary"""
    try:
        engine = get_interview_engine()
        summary = engine.get_interview_summary()
        return jsonify({
            'success': True,
            **summary
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000)