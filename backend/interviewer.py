import random
from raptor_rag.tree.raptor_tree import RAPTORTree
from raptor_rag.llm.llm_client import LLMClient

class InterviewEngine:
    def __init__(self, raptor_tree, llm_client, retriever):
        self.tree = raptor_tree
        self.llm = llm_client
        self.retriever = retriever
        self.history = []
    
    def start_interview(self):
        # Generate first question
        question = self.generate_base_question()
        return question
    
    def submit_answer(self, question, answer):
        # Get context for the question
        context = self.retriever.get_context_for_query(question)
        
        # Evaluate
        evaluation = self.evaluate_and_followup(question, answer, context)
        
        # Store in history
        self.history.append({
            'question': question,
            'answer': answer,
            'evaluation': evaluation
        })
        
        # Decide next action
        if evaluation['needs_followup']:
            return {
                'type': 'followup',
                'question': evaluation['followup_question'],
                'feedback': evaluation['feedback'],
                'score': evaluation.get('score', 5)
            }
        else:
            # Generate new base question
            next_q = self.generate_base_question()
            return {
                'type': 'new_question',
                'question': next_q,
                'feedback': evaluation['feedback'],
                'score': evaluation.get('score', 5)
            }
    
    def generate_base_question(self, difficulty='medium'):
        # Get random concept from tree (use retriever to sample)
        concept = self.get_random_concept_from_tree()
        
        # Ask LLM to generate question
        prompt = f"""Based on this ML concept:
        {concept}
        
        Generate a {difficulty} level THEORETICAL interview question about Machine Learning.
        
        IMPORTANT RULES:
        - Focus on CONCEPTS, THEORY, and UNDERSTANDING
        - Ask about "What is...", "Explain...", "Why does...", "How does... work?"
        - DO NOT ask them to write code, build models, or implement anything
        - DO NOT ask programming or implementation questions
        - This is a conceptual understanding interview, not a coding test
        - Do not go into much technical detail unless necessary
        - Keep it concise and clear
        - Dont ask too many follow-up question unless necessary
        
        Just provide the question without any additional text.
        """
        
        question = self.llm.generate_text(prompt)
        return question

    def get_random_concept_from_tree(self):
        random_index = random.randint(0, len(self.tree.all_nodes) - 1)
        random_node = self.tree.all_nodes[random_index]
        return random_node.get('text', '')
    
    def evaluate_and_followup(self, question, answer, context):
        # Validate answer length
        answer_trimmed = answer.strip()
        answer_length = len(answer_trimmed.split())
        
        # Auto-reject extremely short answers (< 3 words)
        if answer_length < 3:
            return {
                'score': 0,
                'feedback': "Your answer is too brief. Please provide a detailed explanation with at least a few words or sentences.",
                'needs_followup': False,
                'followup_question': ''
            }
        
        prompt = f"""You are a STRICT technical interviewer evaluating Machine Learning knowledge.

CONTEXT FROM DOCUMENTATION:
{context}

QUESTION: {question}
CANDIDATE'S ANSWER: {answer}

EVALUATION CRITERIA:
- Score 0-2: Wrong, irrelevant, or non-answer (like "I don't know", single words, gibberish)
- Score 3-4: Shows attempt but major errors or missing key concepts
- Score 5-6: Partially correct but incomplete or vague
- Score 7-8: Mostly correct with minor gaps
- Score 9-10: Complete, accurate, and well-explained

BE STRICT:
- If the answer is vague or lacks technical details, score LOW (3-5)
- If it doesn't match the context, score 0-2
- Only score high (7+) if the answer demonstrates clear understanding with specifics
- "I don't know" or very short answers = 0

FOLLOW-UP RULES:
- Only ask follow-up if score is 4-7 (partial understanding)
- NO follow-up if score 0-3 (doesn't know) or 8-10 (already good)

Respond ONLY with valid JSON:
{{
    "score": 0-10,
    "feedback": "Explain what's right/wrong and what's missing",
    "needs_followup": true/false,
    "followup_question": "specific question to clarify (only if score 4-7)"
}}"""
        
        evaluation_text = self.llm.generate_text(prompt, temperature=0.2)
        
        evaluation = self.parse_evaluation(evaluation_text)
        
        # Validation: Override needs_followup based on score
        score = evaluation.get('score', 0)
        if score < 4 or score >= 8:
            evaluation['needs_followup'] = False
            evaluation['followup_question'] = ''
        
        # Additional validation: if answer is very short, cap score at 5
        if answer_length < 10 and score > 5:
            print(f"Warning: Short answer ({answer_length} words) got high score ({score}), capping at 5")
            evaluation['score'] = 5
            evaluation['feedback'] = "Your answer is too brief. Please provide more detail and explanation."
            evaluation['needs_followup'] = True
        
        return evaluation
    
    def parse_evaluation(self, evaluation_text):
        """Parse LLM evaluation response into structured dict"""
        import json
        
        try:
            # Try to extract JSON if LLM returns it
            if '{' in evaluation_text:
                start = evaluation_text.find('{')
                end = evaluation_text.rfind('}') + 1
                json_str = evaluation_text[start:end]
                return json.loads(json_str)
        except:
            pass
        
        # Fallback: Parse text format
        result = {
            'feedback': '',
            'needs_followup': False,
            'followup_question': '',
            'score': 5
        }
        
        lines = evaluation_text.lower().split('\n')
        for line in lines:
            if 'feedback:' in line:
                result['feedback'] = line.split(':', 1)[1].strip()
            elif 'needs_followup:' in line:
                result['needs_followup'] = 'true' in line
            elif 'followup_question:' in line:
                result['followup_question'] = line.split(':', 1)[1].strip()
        
        return result
    
    def get_interview_summary(self):
        """Generate final interview performance summary"""
        total_questions = len(self.history)
        avg_score = sum(h['evaluation'].get('score', 5) for h in self.history) / total_questions
        
        return {
            'total_questions': total_questions,
            'average_score': avg_score,
            'performance': 'excellent' if avg_score >= 8 else 'good' if avg_score >= 6 else 'needs_improvement',
            'history': self.history
        }
    
    def get_adaptive_difficulty(self):
        """Adjust difficulty based on performance"""
        if len(self.history) < 2:
            return 'medium'
        
        recent_scores = [h['evaluation'].get('score', 5) for h in self.history[-3:]]
        avg_recent = sum(recent_scores) / len(recent_scores)
        
        if avg_recent >= 8:
            return 'hard'
        elif avg_recent >= 5:
            return 'medium'
        else:
            return 'easy'