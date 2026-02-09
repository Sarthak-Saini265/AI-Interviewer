import ollama

class GeminiClient:
    """Ollama client for local LLM inference"""
    
    def __init__(self, model_name="qwen3:8b", embedding_model="nomic-embed-text"):
        """
        Initialize Ollama client
        Args:
            model_name: Model for text generation (qwen3:8b, mistral, etc.)
            embedding_model: Model for embeddings (nomic-embed-text)
        """
        self.model_name = model_name
        self.embedding_model = embedding_model
        print(f"✓ Ollama client initialized")
        print(f"  Text model: {model_name}")
        print(f"  Embedding model: {embedding_model}")

    def generate_text(self, prompt, max_tokens=1000, temperature=0.7):
        """
        Generate text using Ollama
        Args:
            prompt: Text prompt
            max_tokens: Maximum tokens to generate
            temperature: Creativity (0-1)
        Returns:
            Generated text string
        """
        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[
                    {
                        'role': 'user',
                        'content': prompt
                    }
                ],
                options={
                    'temperature': temperature,
                    'num_predict': max_tokens
                }
            )
            
            return response['message']['content']
            
        except Exception as e:
            print(f"Error generating text: {e}")
            return None

    def generate_embedding(self, text):
        """
        Generate embedding using Ollama
        Args:
            text: Text to embed
        Returns:
            Embedding vector (list of floats)
        """
        try:
            response = ollama.embeddings(
                model=self.embedding_model,
                prompt=text
            )
            
            return response['embedding']
            
        except Exception as e:
            print(f"Error generating embedding: {e}")
            return None