"""IDP Review Studio  -  Streamlit dashboard.   Run from the project folder:  streamlit run src/review_app.py
Tabs: Review | Analytics | Upload | Export.   Reviews are saved in a local SQLite file (idp_reviews.db).
"""
import datetime as dt, glob, json, os, sqlite3, sys, time
import cv2, numpy as np, pandas as pd, plotly.express as px, streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from pipeline import process, REVIEW_THRESHOLD
from preprocess import preprocess

DATA = os.path.join(ROOT, "data", "images"); LABELS = os.path.join(ROOT, "data", "labels")
DB = os.environ.get("IDP_REVIEW_DB", os.path.join(ROOT, "idp_reviews.db")); os.makedirs(DATA, exist_ok=True); os.makedirs(os.path.dirname(DB), exist_ok=True)
FIELD_NAMES = {"name_en": "Name", "dob": "Date of birth", "phone": "Mobile", "nid": "NID number", "email": "Email", "amount": "Amount (BDT)"}
ORDER = ["name_en", "dob", "phone", "nid", "email", "amount"]

st.set_page_config(page_title="IDP Review Studio", page_icon="📄", layout="wide")
st.markdown("""<style>
.block-container{padding-top:3.2rem}
.hero{background:linear-gradient(120deg,#1f3a6b 0%,#3b6fd4 60%,#6a8fe8 100%);padding:20px 26px;border-radius:16px;color:#fff;margin-bottom:14px}
.hero h1{margin:0;font-size:1.9rem;color:#fff}.hero p{margin:4px 0 0;opacity:.9}
.badge{padding:2px 10px;border-radius:12px;font-size:.78rem;font-weight:700;display:inline-block}
.ok{background:#dcfce7;color:#166534}.warn{background:#fef3c7;color:#92400e}.bad{background:#fee2e2;color:#991b1b}
.pill{padding:3px 12px;border-radius:14px;font-size:.8rem;font-weight:700}
.p-pending{background:#e0e7ff;color:#3730a3}.p-approved{background:#dcfce7;color:#166534}.p-rejected{background:#fee2e2;color:#991b1b}
div[data-testid="stMetric"]{background:rgba(120,140,200,.10);border:1px solid rgba(120,140,200,.25);padding:10px 14px;border-radius:12px}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>📄 IDP Review Studio</h1><p>Intelligent Document Processing &nbsp;|&nbsp; Bangla + English OCR &nbsp;|&nbsp; Human-in-the-loop review</p></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- database
def conn():
    c = sqlite3.connect(DB)
    c.execute("""CREATE TABLE IF NOT EXISTS reviews(doc TEXT PRIMARY KEY, reviewer TEXT, status TEXT, reviewed_at TEXT,
                 seconds REAL, needed_review INT, corrections TEXT, fields_json TEXT)""")
    return c

def load_reviews():
    with conn() as c: return pd.read_sql("SELECT * FROM reviews", c)

def save_review(doc, status, fields, original, needed, seconds, reviewer):
    corr = [k for k in fields if (fields[k] or "") != (original.get(k) or "")]
    with conn() as c:
        c.execute("INSERT OR REPLACE INTO reviews VALUES (?,?,?,?,?,?,?,?)",
                  (doc, reviewer, status, dt.datetime.now().isoformat(timespec="seconds"), seconds, int(needed),
                   json.dumps(corr), json.dumps(fields, ensure_ascii=False)))

# ---------------------------------------------------------------- processing (cached)
@st.cache_data(show_spinner="Reading document with OCR...")
def run(path): return process(path)

@st.cache_data(show_spinner=False)
def pre_image(path): return preprocess(cv2.imread(path))

def ensure_all(files):
    bar = st.progress(0.0, text="Processing documents...")
    for i, f in enumerate(files):
        run(f); bar.progress((i + 1) / len(files), text=f"Processing {i+1}/{len(files)}")
    bar.empty()

def is_flagged(res, thr): return any(f["confidence"] < thr for f in res["fields"].values())

def truth_of(doc):
    p = os.path.join(LABELS, doc.replace(".png", ".json"))
    return json.load(open(p, encoding="utf-8"))["fields"] if os.path.exists(p) else None

# ---------------------------------------------------------------- sidebar
files = sorted(glob.glob(os.path.join(DATA, "*.png")))
if not files: st.error("No images found in data/images. Run generate_data.py first."); st.stop()
reviews = load_reviews(); status = dict(zip(reviews.doc, reviews.status)) if len(reviews) else {}
with st.sidebar:
    st.header("⚙️ Settings")
    reviewer = st.text_input("Reviewer name", value="Kamrul")
    thr = st.slider("Review threshold", 0.0, 1.0, REVIEW_THRESHOLD, 0.05, help="Fields with confidence below this are sent to review.")
    mode = st.radio("Show documents", ["All", "Pending", "Needs review", "Approved", "Rejected"], key="filter")
    demo = st.toggle("Demo mode: compare with ground truth", value=False, help="Works for synthetic data that has label files.")
    done = sum(1 for f in files if status.get(os.path.basename(f)) in ("approved", "rejected"))
    st.progress(done / len(files), text=f"Reviewed {done} of {len(files)}")

tab_review, tab_an, tab_up, tab_ex = st.tabs(["🔍 Review", "📊 Analytics", "⬆️ Upload", "📦 Export"])

# ---------------------------------------------------------------- review tab
with tab_review:
    if mode == "Needs review": ensure_all(files)
    docs = []
    for f in files:
        n = os.path.basename(f); s = status.get(n, "pending")
        if mode == "Pending" and s != "pending": continue
        if mode == "Approved" and s != "approved": continue
        if mode == "Rejected" and s != "rejected": continue
        if mode == "Needs review" and (s != "pending" or not is_flagged(run(f), thr)): continue
        docs.append(n)
    if not docs: st.info("No documents match this filter.")
    else:
        st.session_state.setdefault("idx", 0)
        st.session_state.idx = min(st.session_state.idx, len(docs) - 1)
        def go(delta): st.session_state.idx = (st.session_state.idx + delta) % len(docs)
        n1, n2, n3, n4 = st.columns([1, 1, 3, 2])
        n1.button("⬅️ Previous", on_click=go, args=(-1,)); n2.button("Next ➡️", on_click=go, args=(1,))
        pick = n3.selectbox("Document", docs, index=st.session_state.idx, label_visibility="collapsed")
        st.session_state.idx = docs.index(pick)
        doc = pick; path = os.path.join(DATA, doc); res = run(path)
        if st.session_state.get("opened_doc") != doc: st.session_state.opened_doc = doc; st.session_state.opened_at = time.time()
        stt = status.get(doc, "pending"); flagged = is_flagged(res, thr)
        n4.markdown(f'<span class="pill p-{stt}">{stt.upper()}</span> &nbsp; {len(docs)} shown', unsafe_allow_html=True)

        # summary metrics
        confs = [f["confidence"] for f in res["fields"].values()]
        m1, m2, m3 = st.columns(3)
        m1.metric("Fields extracted", sum(1 for f in res["fields"].values() if f["value"]))
        m2.metric("Need checking", sum(1 for c in confs if c < thr))
        m3.metric("Average confidence", f"{np.mean(confs):.0%}")

        left, right = st.columns([1, 1], gap="large")
        with left:
            t1, t2 = st.tabs(["Original scan", "After preprocessing"])
            t1.image(path, width="stretch"); t2.image(pre_image(path), width="stretch")
            with st.expander("Raw OCR text"): st.code(res["text"], language=None)
        with right:
            (st.warning if flagged else st.success)("Some fields need your attention." if flagged else "All fields passed validation.")
            truth = truth_of(doc) if demo else None
            for k in ORDER:
                f = res["fields"].get(k)
                if f is None: continue
                c = f["confidence"]; cls, txt = ("ok", "OK") if c >= 0.95 else (("warn", "UNSURE") if c >= thr else ("bad", "CHECK"))
                extra = ""
                if truth: extra = " &nbsp;✅ matches truth" if (f["value"] or "").replace(",", "") == truth[k].replace(",", "") else f" &nbsp;❌ truth: {truth[k]}"
                st.markdown(f"**{FIELD_NAMES[k]}** &nbsp;<span class='badge {cls}'>{txt} {c:.0%}</span>{extra}", unsafe_allow_html=True)
                st.text_input(FIELD_NAMES[k], value=f["value"] or "", key=f"{doc}-{k}", label_visibility="collapsed")
            original = {k: f["value"] for k, f in res["fields"].items()}
            def finish(status_value):
                vals = {k: st.session_state.get(f"{doc}-{k}", original.get(k)) for k in original}
                save_review(doc, status_value, vals, original, flagged, time.time() - st.session_state.opened_at, reviewer)
                st.toast(f"{doc} {status_value}", icon="✅" if status_value == "approved" else "🚫")
                go(1)
            b1, b2 = st.columns(2)
            b1.button("✅ Approve", type="primary", on_click=finish, args=("approved",))
            b2.button("🚫 Reject", on_click=finish, args=("rejected",))

# ---------------------------------------------------------------- analytics tab
with tab_an:
    reviews = load_reviews()
    st.subheader("Review progress")
    a, b, c, d = st.columns(4)
    appr = int((reviews.status == "approved").sum()) if len(reviews) else 0
    rej = int((reviews.status == "rejected").sum()) if len(reviews) else 0
    a.metric("Documents", len(files)); b.metric("Approved", appr); c.metric("Rejected", rej); d.metric("Pending", len(files) - appr - rej)
    g1, g2 = st.columns(2)
    prog = pd.DataFrame({"status": ["Approved", "Rejected", "Pending"], "count": [appr, rej, len(files) - appr - rej]})
    g1.plotly_chart(px.pie(prog, names="status", values="count", hole=.55, title="Review status",
                           color="status", color_discrete_map={"Approved": "#22c55e", "Rejected": "#ef4444", "Pending": "#6366f1"}), width="stretch")
    if len(reviews):
        corr = pd.Series([k for lst in reviews.corrections.apply(json.loads) for k in lst]).value_counts()
        if len(corr): g2.plotly_chart(px.bar(x=[FIELD_NAMES.get(k, k) for k in corr.index], y=corr.values, title="Fields corrected by reviewers",
                                              labels={"x": "", "y": "corrections"}, color_discrete_sequence=["#3b6fd4"]), width="stretch")
        else: g2.info("No corrections made yet.")
        st.metric("Average review time per document", f"{reviews.seconds.mean():.0f} s")
    st.subheader("Model confidence")
    if st.button("Process all documents for statistics"):
        ensure_all(files); st.session_state.stats_ready = True
    if st.session_state.get("stats_ready"):
        rows = []
        for f in files:
            r = run(f)
            for k, v in r["fields"].items(): rows.append({"doc": os.path.basename(f), "field": FIELD_NAMES.get(k, k), "confidence": v["confidence"], "flagged": v["confidence"] < thr})
        df = pd.DataFrame(rows)
        docs_flag = df.groupby("doc").flagged.any()
        s1, s2, s3 = st.columns(3)
        s1.metric("Documents needing review", f"{int(docs_flag.sum())} / {len(docs_flag)}", f"{docs_flag.mean():.0%}", delta_color="off")
        s2.metric("Fields sent to review", f"{int(df.flagged.sum())} / {len(df)}", f"{df.flagged.mean():.1%}", delta_color="off")
        s3.metric("Average confidence", f"{df.confidence.mean():.0%}")
        h1, h2 = st.columns(2)
        by = df.groupby("field").flagged.mean().mul(100).round(1).reset_index()
        h1.plotly_chart(px.bar(by, x="field", y="flagged", title="% of fields flagged for review, by field", labels={"flagged": "% flagged", "field": ""},
                               color_discrete_sequence=["#f59e0b"]), width="stretch")
        h2.plotly_chart(px.histogram(df, x="confidence", nbins=10, title="Confidence distribution", color_discrete_sequence=["#3b6fd4"]), width="stretch")
    else:
        st.caption("Click the button above to process every document; model charts will appear here.")

# ---------------------------------------------------------------- upload tab
with tab_up:
    st.subheader("Upload new documents")
    ups = st.file_uploader("PNG / JPG scans", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
    if ups and st.button("Process uploaded files", type="primary"):
        rows = []
        for u in ups:
            name = f"upload_{dt.datetime.now():%Y%m%d_%H%M%S}_{u.name.rsplit('.',1)[0]}.png"; p = os.path.join(DATA, name)
            cv2.imwrite(p, cv2.imdecode(np.frombuffer(u.read(), np.uint8), cv2.IMREAD_COLOR)); r = run(p)
            rows.append({"file": name, "needs review": is_flagged(r, thr), **{k: v["value"] for k, v in r["fields"].items()}})
        st.success(f"{len(rows)} document(s) processed. They now appear in the Review tab."); st.dataframe(pd.DataFrame(rows), width="stretch")

# ---------------------------------------------------------------- export tab
with tab_ex:
    st.subheader("Export approved records")
    reviews = load_reviews(); ok = reviews[reviews.status == "approved"] if len(reviews) else reviews
    if len(ok):
        flat = pd.DataFrame([{"document": r.doc, "reviewer": r.reviewer, "reviewed_at": r.reviewed_at, **json.loads(r.fields_json)} for r in ok.itertuples()])
        st.dataframe(flat, width="stretch")
        e1, e2 = st.columns(2)
        e1.download_button("⬇️ Download CSV", flat.to_csv(index=False).encode("utf-8-sig"), "approved_records.csv", "text/csv")
        e2.download_button("⬇️ Download JSON", flat.to_json(orient="records", force_ascii=False, indent=1), "approved_records.json", "application/json")
    else: st.info("Approve some documents in the Review tab first.")
