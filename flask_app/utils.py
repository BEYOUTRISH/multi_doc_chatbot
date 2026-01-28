from PyPDF2 import PdfReader
from PyPDF2.errors import EmptyFileError

def extract_text(file_path):
    text = ""

    try:
        if file_path.lower().endswith(".pdf"):
            reader = PdfReader(file_path)
            for page in reader.pages:
                text += page.extract_text() or ""

        elif file_path.lower().endswith(".txt"):
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()

    except EmptyFileError:
        print(f"[WARNING] Empty PDF skipped: {file_path}")
        return ""

    except Exception as e:
        print(f"[ERROR] Failed to read {file_path}: {e}")
        return ""

    return text
