from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pypdf import PdfReader
from docx import Document as DocxDocument
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import json, subprocess, sys, time, threading, os

# Load variables from a local .env file if python-dotenv is installed (optional).
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / '.env')
except Exception:
    pass

# --- Supabase (optional) ------------------------------------------------------
# The app records every chat/search output in a Supabase table when credentials
# are present. If they are missing, the app runs exactly as before and simply
# skips saving, so nothing breaks for a plain local setup.
SUPABASE_URL = os.environ.get('SUPABASE_URL')
SUPABASE_KEY = os.environ.get('SUPABASE_KEY')
SUPABASE_TABLE = os.environ.get('SUPABASE_TABLE', 'chat_outputs')
SUPABASE_DOCS_TABLE = os.environ.get('SUPABASE_DOCS_TABLE', 'documents')
SUPABASE_BUCKET = os.environ.get('SUPABASE_BUCKET', 'documents')
supabase = None
try:
    if SUPABASE_URL and SUPABASE_KEY:
        from supabase import create_client
        supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
        print(f'Supabase connected · saving outputs to table "{SUPABASE_TABLE}".')
    else:
        print('Supabase not configured · outputs will not be saved remotely. '
              'Set SUPABASE_URL and SUPABASE_KEY to enable.')
except Exception as e:
    supabase = None
    print(f'Supabase init failed ({e}) · continuing without remote storage.')

def save_output(question: str, answer: str, sources: list):
    """Persist one chat output to Supabase. Never raises into the request."""
    if not supabase:
        return
    try:
        supabase.table(SUPABASE_TABLE).insert({
            'question': question,
            'answer': answer,
            'sources': sources,
        }).execute()
    except Exception as e:
        print(f'Could not save output to Supabase: {e}')

def upload_file_to_storage(stored_name: str, raw: bytes, content_type: str):
    """Upload the raw file to a Supabase Storage bucket. Returns the stored path or None."""
    if not supabase:
        return None
    try:
        supabase.storage.from_(SUPABASE_BUCKET).upload(
            stored_name, raw,
            {'content-type': content_type or 'application/octet-stream', 'upsert': 'true'},
        )
        return stored_name
    except Exception as e:
        print(f'Could not upload "{stored_name}" to Supabase Storage: {e}')
        return None

def save_document_record(name, stored_name, characters, chunk_count, storage_path, content):
    """Persist document metadata and extracted text to the documents table."""
    if not supabase:
        return
    try:
        supabase.table(SUPABASE_DOCS_TABLE).insert({
            'name': name,
            'stored_name': stored_name,
            'characters': characters,
            'chunks': chunk_count,
            'storage_path': storage_path,
            'content': content,
        }).execute()
    except Exception as e:
        print(f'Could not save document record to Supabase: {e}')

BASE = Path(__file__).resolve().parent
UPLOADS, DATA, CHECKPOINTS = BASE/'uploads', BASE/'data', BASE/'checkpoints'
for folder in (UPLOADS, DATA, CHECKPOINTS): folder.mkdir(exist_ok=True)
DB = DATA/'documents.json'
TRAIN_TEXT = DATA/'train.txt'
app = FastAPI(title='MiniGPT Studio')
app.mount('/static', StaticFiles(directory=BASE/'static'), name='static')
training = {'running': False, 'status': 'Not started', 'log': ''}
lock = threading.Lock()

def load_db():
    if DB.exists():
        try: return json.loads(DB.read_text(encoding='utf-8'))
        except Exception: return []
    return []

def save_db(items): DB.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding='utf-8')

def extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == '.txt': return path.read_text(encoding='utf-8', errors='ignore')
    if ext == '.pdf': return '\n'.join(page.extract_text() or '' for page in PdfReader(str(path)).pages)
    if ext == '.docx': return '\n'.join(p.text for p in DocxDocument(str(path)).paragraphs)
    raise ValueError('Supported formats are TXT, PDF and DOCX.')

def make_chunks(text, size=1000, overlap=150):
    text = ' '.join(text.split())
    return [text[i:i+size] for i in range(0, len(text), size-overlap)] if text else []

@app.get('/', response_class=HTMLResponse)
def home(): return (BASE/'templates'/'index.html').read_text(encoding='utf-8')

@app.get('/api/documents')
def documents():
    return [{'name': d['name'], 'chunks': len(d['chunks']), 'characters': d['characters']} for d in load_db()]

@app.post('/api/upload')
async def upload(files: list[UploadFile] = File(...)):
    db, added = load_db(), []
    for up in files:
        original = Path(up.filename or 'upload').name
        ext = Path(original).suffix.lower()
        if ext not in {'.txt', '.pdf', '.docx'}: raise HTTPException(400, f'{original}: supported formats are TXT, PDF and DOCX.')
        raw = await up.read()
        if len(raw) > 25 * 1024 * 1024: raise HTTPException(413, f'{original} exceeds 25 MB.')
        target = UPLOADS / original
        if target.exists(): target = UPLOADS / f'{target.stem}_{int(time.time())}{target.suffix}'
        target.write_bytes(raw)
        try: extracted = extract_text(target)
        except Exception as e:
            target.unlink(missing_ok=True)
            raise HTTPException(400, f'Could not read {original}: {e}')
        parts = make_chunks(extracted)
        if not parts:
            target.unlink(missing_ok=True)
            raise HTTPException(400, f'No selectable text found in {original}. Scanned PDFs need OCR first.')
        storage_path = upload_file_to_storage(target.name, raw, up.content_type)
        save_document_record(original, target.name, len(extracted), len(parts), storage_path, extracted)
        db.append({'name': original, 'stored_name': target.name, 'characters': len(extracted), 'chunks': parts})
        added.append({'name': original, 'chunks': len(parts), 'characters': len(extracted)})
    save_db(db)
    return {'uploaded': added}

class ChatRequest(BaseModel): question: str

@app.post('/api/chat')
def chat(req: ChatRequest):
    def respond(answer, sources, passages=None):
        save_output(req.question, answer, sources)
        return {'answer': answer, 'sources': sources, 'passages': passages or []}
    passages = [(d['name'], chunk) for d in load_db() for chunk in d['chunks']]
    if not passages: return respond('Upload documents first.', [])
    try:
        vec = TfidfVectorizer(stop_words='english')
        matrix = vec.fit_transform([p[1] for p in passages] + [req.question])
        scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    except ValueError: return respond('No matching text found. Try another question.', [])
    best = scores.argsort()[::-1][:3]
    matches = [(passages[i][0], passages[i][1], float(scores[i])) for i in best if scores[i] > 0]
    if not matches: return respond('I could not find a relevant passage in your uploaded documents.', [])
    cards = [{'source': name, 'text': text, 'score': round(score, 3)} for name, text, score in matches]
    answer = 'Relevant passages found (this starter uses retrieval, not generated LLM answers):\n\n' + '\n\n'.join('• ' + text for _, text, _ in matches)
    return respond(answer, list(dict.fromkeys(name for name, _, _ in matches)), cards)

@app.get('/api/outputs')
def outputs():
    """Return recent saved outputs from Supabase (newest first), or an empty list."""
    if not supabase: return {'configured': False, 'items': []}
    try:
        res = supabase.table(SUPABASE_TABLE).select('*').order('created_at', desc=True).limit(20).execute()
        return {'configured': True, 'items': res.data or []}
    except Exception as e:
        return {'configured': True, 'items': [], 'error': str(e)}

def run_training():
    with lock:
        training.update(running=True, status='Training', log='Preparing corpus...')
    try:
        docs = load_db()
        corpus = '\n\n'.join(' '.join(d['chunks']) for d in docs)
        if len(corpus.strip()) < 100: raise RuntimeError('Upload more text first (at least 100 characters).')
        TRAIN_TEXT.write_text(corpus, encoding='utf-8')
        proc = subprocess.run([sys.executable, str(BASE/'train.py')], cwd=BASE, capture_output=True, text=True, timeout=3600)
        training['log'] = (proc.stdout or '') + ('\n' + proc.stderr if proc.stderr else '')
        training['status'] = 'Training completed' if proc.returncode == 0 else 'Training failed'
    except Exception as e:
        training['status'] = f'Error: {e}'
        training['log'] += str(e)
    finally: training['running'] = False

@app.post('/api/train')
def start_training(background: BackgroundTasks):
    if training['running']: raise HTTPException(409, 'Training is already running.')
    background.add_task(run_training)
    return {'message': 'Training job started.'}

@app.get('/api/train-status')
def train_status(): return training

@app.get('/api/health')
def health(): return {'documents': len(load_db()), 'checkpoint_exists': (CHECKPOINTS/'minigpt.pt').exists(), 'supabase': supabase is not None, 'bucket': SUPABASE_BUCKET if supabase else None}
