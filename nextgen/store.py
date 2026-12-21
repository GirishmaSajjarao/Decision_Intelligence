import os, sqlite3, json, secrets, hashlib, hmac, time
from pathlib import Path
from contextlib import contextmanager

ROOT = Path(os.environ.get("NEXTGEN_DATA_DIR", Path(__file__).resolve().parents[1] / "data")).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
DB = ROOT / "nextgen.sqlite3"
STAGES = ["profile","task","clean","eda","features","train","evaluate","explain","predict","decisions","review","monitor","reports"]

@contextmanager
def conn():
    c=sqlite3.connect(DB, timeout=30)
    c.row_factory=sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    try:
        yield c
        c.commit()
    except Exception:
        c.rollback()
        raise
    finally:
        c.close()

def init():
    with conn() as c:
        c.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS users(id TEXT PRIMARY KEY,email TEXT UNIQUE NOT NULL,password TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY,user_id TEXT REFERENCES users(id) ON DELETE CASCADE,expires REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS projects(id TEXT PRIMARY KEY,user_id TEXT REFERENCES users(id) ON DELETE CASCADE,name TEXT NOT NULL,created REAL NOT NULL,state TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY,user_id TEXT,project_id TEXT,event TEXT,time REAL);
        """)
        for r in c.execute("SELECT id,state FROM projects").fetchall():
            s=json.loads(r["state"])
            if s.get("job",{}).get("status")=="running":
                s["job"]={"status":"error","detail":"Server restarted while training; rerun training."}
                c.execute("UPDATE projects SET state=? WHERE id=?",(json.dumps(s),r["id"]))

def uid(): return secrets.token_hex(16)
def password_hash(p, salt=None):
    salt=bytes.fromhex(salt) if salt else secrets.token_bytes(16)
    return salt.hex()+":"+hashlib.scrypt(p.encode(),salt=salt,n=16384,r=8,p=1).hex()
def verify(p, saved):
    return hmac.compare_digest(password_hash(p,saved.split(":")[0]),saved)
def token_hash(t): return hashlib.sha256(t.encode()).hexdigest()
def new_session(user):
    t=secrets.token_urlsafe(32)
    with conn() as c:
        c.execute("DELETE FROM sessions WHERE expires<?",(time.time(),))
        c.execute("INSERT INTO sessions VALUES(?,?,?)",(token_hash(t),user,time.time()+86400*7))
    return t
def get_user(t):
    with conn() as c:
        return c.execute("SELECT users.id, users.email FROM sessions JOIN users ON users.id=sessions.user_id WHERE token=? AND expires>?",(token_hash(t or ""),time.time())).fetchone()
def blank(): return {"dataset":None,"versions":[],"completed":[],"results":{},"job":{"status":"idle"},"models":[]}
def project(user,pid):
    with conn() as c:
        r=c.execute("SELECT * FROM projects WHERE id=? AND user_id=?",(pid,user)).fetchone()
    if not r: raise KeyError("Project not found.")
    return dict(r)|{"state":json.loads(r["state"])}
def save(user,pid,state,event):
    with conn() as c:
        c.execute("UPDATE projects SET state=? WHERE id=? AND user_id=?",(json.dumps(state,allow_nan=False),pid,user))
        c.execute("INSERT INTO audit(user_id,project_id,event,time) VALUES(?,?,?,?)",(user,pid,event,time.time()))
def folder(user,pid,version=None):
    return ROOT/"artifacts"/user/pid/(version or "")
def check_stage(s,stage):
    if not s.get("dataset"): raise ValueError("Upload and validate a dataset first. All downstream stages are locked.")
    if stage not in STAGES: raise ValueError("Unknown stage.")
    missing=[x for x in STAGES[:STAGES.index(stage)] if x not in s["completed"]]
    if missing: raise ValueError("Complete "+missing[0]+" first.")
def finish(s,stage,result):
    if stage not in s["completed"]: s["completed"].append(stage)
    s["results"][stage]=result
