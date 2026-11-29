"""Week 7: REST API for the IDP system.   Run:  uvicorn api:app --reload --app-dir src     Docs: http://127.0.0.1:8000/docs
Database: SQLite by default; set IDP_DATABASE_URL=postgresql+psycopg2://user:pass@host/db to use PostgreSQL.
"""
import csv, io, json, os, time, uuid
from datetime import datetime
from typing import Dict, Optional
import cv2
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, func
from sqlalchemy.orm import declarative_base, sessionmaker
from pipeline import process

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_URL = os.environ.get("IDP_DATABASE_URL", f"sqlite:///{os.path.join(ROOT, 'idp_api.db')}")
UPLOAD_DIR = os.environ.get("IDP_UPLOAD_DIR", os.path.join(ROOT, "uploads")); os.makedirs(UPLOAD_DIR, exist_ok=True)
MAX_BYTES = 10 * 1024 * 1024
engine = create_engine(DB_URL, connect_args={"check_same_thread": False} if DB_URL.startswith("sqlite") else {})
Session = sessionmaker(bind=engine); Base = declarative_base()

class Document(Base):
    __tablename__ = "documents"
    id = Column(Integer, primary_key=True); original_name = Column(String(255)); stored_name = Column(String(80))
    uploaded_at = Column(DateTime, default=datetime.utcnow); status = Column(String(20), default="processed")   # processed | approved
    needs_review = Column(Boolean, default=False); seconds = Column(Float); raw_text = Column(Text); fields_json = Column(Text)

class Audit(Base):
    __tablename__ = "audit_log"
    id = Column(Integer, primary_key=True); doc_id = Column(Integer, ForeignKey("documents.id")); action = Column(String(40))
    actor = Column(String(80)); at = Column(DateTime, default=datetime.utcnow)

Base.metadata.create_all(engine)
app = FastAPI(title="IDP API", version="1.0", description="Intelligent Document Processing - Bangla + English")

class FieldsIn(BaseModel):
    fields: Dict[str, Optional[str]]

def _doc(db, doc_id):
    d = db.get(Document, doc_id)
    if not d: raise HTTPException(404, "Document not found")
    return d

def _out(d): return {"id": d.id, "file": d.original_name, "status": d.status, "needs_review": d.needs_review,
                     "seconds": round(d.seconds or 0, 2), "uploaded_at": d.uploaded_at.isoformat(timespec="seconds"), "fields": json.loads(d.fields_json)}

def _audit(db, doc_id, action, actor): db.add(Audit(doc_id=doc_id, action=action, actor=actor or "anonymous"))

@app.get("/health")
def health(): return {"status": "ok"}

@app.post("/documents")
async def upload(file: UploadFile = File(...), x_user: Optional[str] = Header(None)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in (".png", ".jpg", ".jpeg"): raise HTTPException(400, "Only PNG or JPG images are accepted")
    data = await file.read()
    if len(data) > MAX_BYTES: raise HTTPException(413, "File larger than 10 MB")
    stored = f"{uuid.uuid4().hex}{ext}"; path = os.path.join(UPLOAD_DIR, stored)       # generated name, never the user's
    open(path, "wb").write(data)
    if cv2.imread(path) is None: os.remove(path); raise HTTPException(400, "File is not a readable image")
    t0 = time.time(); res = process(path); sec = time.time() - t0
    with Session() as db:
        d = Document(original_name=file.filename, stored_name=stored, needs_review=res["needs_review"], seconds=sec,
                     raw_text=res["text"], fields_json=json.dumps(res["fields"], ensure_ascii=False))
        db.add(d); db.flush(); _audit(db, d.id, "uploaded", x_user); db.commit(); return _out(d)

@app.get("/documents")
def list_documents(status: Optional[str] = None, limit: int = 50):
    with Session() as db:
        q = db.query(Document).order_by(Document.id.desc())
        if status: q = q.filter(Document.status == status)
        return [_out(d) for d in q.limit(limit).all()]

@app.get("/documents/{doc_id}")
def get_document(doc_id: int):
    with Session() as db: return _out(_doc(db, doc_id))

@app.put("/documents/{doc_id}/fields")
def correct_fields(doc_id: int, body: FieldsIn, x_user: Optional[str] = Header(None)):
    with Session() as db:
        d = _doc(db, doc_id); cur = json.loads(d.fields_json)
        for k, v in body.fields.items():
            if k not in cur: raise HTTPException(400, f"Unknown field: {k}")
            cur[k]["value"] = v; cur[k]["confidence"] = 1.0; cur[k]["valid"] = True      # human-verified
        d.fields_json = json.dumps(cur, ensure_ascii=False); _audit(db, doc_id, "corrected:" + ",".join(body.fields), x_user)
        db.commit(); return _out(d)

@app.post("/documents/{doc_id}/approve")
def approve(doc_id: int, x_user: Optional[str] = Header(None)):
    with Session() as db:
        d = _doc(db, doc_id); d.status = "approved"; _audit(db, doc_id, "approved", x_user); db.commit(); return _out(d)

@app.get("/export")
def export(format: str = "json"):
    with Session() as db: docs = [_out(d) for d in db.query(Document).filter(Document.status == "approved").all()]
    rows = [{"id": d["id"], "file": d["file"], **{k: v["value"] for k, v in d["fields"].items()}} for d in docs]
    if format == "json": return rows
    if format != "csv": raise HTTPException(400, "format must be json or csv")
    buf = io.StringIO()
    if rows: w = csv.DictWriter(buf, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return PlainTextResponse(buf.getvalue(), media_type="text/csv")

@app.get("/analytics/summary")
def summary():
    with Session() as db:
        total = db.query(func.count(Document.id)).scalar() or 0
        approved = db.query(func.count(Document.id)).filter(Document.status == "approved").scalar() or 0
        flagged = db.query(func.count(Document.id)).filter(Document.needs_review.is_(True)).scalar() or 0
        avg = db.query(func.avg(Document.seconds)).scalar() or 0
    return {"documents": total, "approved": approved, "needing_review": flagged,
            "review_rate": round(flagged / total, 3) if total else 0, "avg_processing_seconds": round(float(avg), 2)}
