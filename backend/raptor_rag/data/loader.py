import os
from pathlib import Path

class DocumentLoader:
    def __init__(self, source="data/raw_docs"):
        self.source = source

    def load_documents(self):
        documents = []
        supported_extensions = {'.pdf', '.txt', '.docx', '.doc', '.md'}

        for root, dirs, files in os.walk(self.source):
            # Skip hidden directories
            dirs[:] = [d for d in dirs if not d.startswith('.')]
            
            for file in files:
                # Skip hidden files
                if file.startswith('.'):
                    continue
                    
                file_path = Path(root) / file
                if file_path.suffix.lower() in supported_extensions:
                    try:
                        text = self._extract_text(file_path)
                        if text and text.strip():  # Only add non-empty documents
                            documents.append({
                                'text': text,
                                'filename': file,
                                'path': str(file_path),
                                'extension': file_path.suffix.lower(),
                                'source_folder': Path(root).name  # Track which folder it came from
                            })
                            print(f"✓ Loaded: {file}")
                    except Exception as e:
                        print(f"✗ Error processing {file_path}: {e}")

        print(f"\nTotal documents loaded: {len(documents)}")
        return documents
    
    def _extract_text(self, file_path):
        if file_path.suffix.lower() == '.pdf':
            return self._extract_text_from_pdf(file_path)
        elif file_path.suffix.lower() in {'.txt', '.md'}:
            return self._extract_text_from_txt(file_path)
        elif file_path.suffix.lower() in {'.docx', '.doc'}:
            return self._extract_text_from_docx(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_path.suffix}")
    
    def _extract_text_from_txt(self, file_path):
        """Extract text from text and markdown files"""
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
        except Exception as e:
            print(f"Error reading text file {file_path}: {e}")
            return None
    
    def _extract_text_from_pdf(self, file_path):
        """Extract text from PDF files using PyPDF2"""
        try:
            import PyPDF2
            text = []
            with open(file_path, 'rb') as f:
                pdf_reader = PyPDF2.PdfReader(f)
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text.append(page_text)
            return '\n'.join(text)
        except ImportError:
            print("PyPDF2 not installed. Run: pip install PyPDF2")
            return None
        except Exception as e:
            print(f"Error reading PDF {file_path}: {e}")
            return None
    
    def _extract_text_from_docx(self, file_path):
        """Extract text from DOCX files"""
        try:
            from docx import Document
            doc = Document(file_path)
            text = []
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text.append(paragraph.text)
            return '\n'.join(text)
        except ImportError:
            print("python-docx not installed. Run: pip install python-docx")
            return None
        except Exception as e:
            print(f"Error reading DOCX {file_path}: {e}")
            return None
        