import os, tempfile, unittest, time
from pathlib import Path
os.environ["NEXTGEN_DATA_DIR"]=tempfile.mkdtemp(prefix="nextgen-test-")
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
from fastapi.testclient import TestClient
from nextgen.app import app
from nextgen.store import STAGES
from nextgen.data import parse
import pandas as pd
from io import BytesIO
BASE=Path(__file__).resolve().parents[1]

class TestWorkflow(unittest.TestCase):
    def setUp(self):
        self.c=TestClient(app)
        email=f"user{time.time_ns()}@test.example"
        self.creds={"email":email,"password":"strong-test-password"}
        self.assertEqual(self.c.post("/api/register",json=self.creds).status_code,200)
        r=self.c.post("/api/projects",json={"name":"Test project"}); self.assertEqual(r.status_code,200)
        self.p="/api/projects/"+r.json()["id"]
    def runstage(self,stage,payload=None):
        r=self.c.post(self.p+"/stages/"+stage,json=payload or {})
        self.assertEqual(r.status_code,200,r.text)
        return r.json()["state"]
    def test_upload_gate_and_isolation(self):
        for stage in STAGES:
            self.assertEqual(self.c.post(self.p+"/stages/"+stage,json={}).status_code,422,stage)
            self.assertEqual(self.c.get(self.p+"/stages/"+stage).status_code,422,stage)
        r=self.c.post(self.p+"/upload",files={"file":("invalid.exe",b"not data")})
        self.assertEqual(r.status_code,422); self.assertIsNone(self.c.get(self.p).json()["state"]["dataset"])
        self.assertEqual(self.c.post(self.p+"/sample/demo_classification.csv").status_code,200)
        self.assertEqual(self.c.post(self.p+"/stages/task",json={}).status_code,422)
        self.runstage("profile")
        other=TestClient(app)
        other.post("/api/register",json={"email":f"other{time.time_ns()}@test.example","password":"another-password"})
        self.assertEqual(other.get(self.p).status_code,404)
        self.assertEqual(other.post(self.p+"/stages/profile",json={}).status_code,404)
        self.assertEqual(other.post(self.p+"/upload",files={"file":("x.csv",b"x\n1\n2\n3\n4\n5")}).status_code,404)
        self.assertEqual(self.c.post("/api/logout",json={}).status_code,200)
        self.assertEqual(self.c.get(self.p).status_code,401)
        self.assertEqual(self.c.post("/api/login",json=self.creds).status_code,200)
        self.assertIn("profile",self.c.get(self.p).json()["state"]["completed"])
    def workflow(self,task,filename,config,records=None):
        r=self.c.post(self.p+"/upload",files={"file":(filename,(BASE/"sample_data"/filename).read_bytes(),"text/csv")})
        self.assertEqual(r.status_code,200,r.text)
        s=self.runstage("profile"); self.assertEqual(s["results"]["profile"]["rows"],240)
        self.runstage("task",dict(task=task,**config))
        for stage in ["clean","eda","features","train"]: self.runstage(stage)
        for _ in range(200):
            s=self.c.get(self.p).json()["state"]
            if s["job"]["status"]!="running": break
            time.sleep(.1)
        self.assertEqual(s["job"]["status"],"done",s["job"])
        self.assertGreaterEqual(len(s["results"]["train"]["candidates"]),2)
        self.assertGreater(s["results"]["train"]["test_rows"],0)
        self.runstage("evaluate");self.runstage("explain")
        if task=="forecasting": s=self.runstage("predict",{"horizon":4}); self.assertEqual(s["results"]["predict"]["rows"],4)
        else:
            self.assertEqual(self.c.post(self.p+"/stages/predict",json={"records":[{"wrong":1}]}).status_code,422)
            s=self.runstage("predict",{"records":records})
            self.assertEqual(s["results"]["predict"]["rows"],len(records))
        batch=s["results"]["predict"]["id"]
        self.assertEqual(self.c.get(self.p+"/predictions/"+batch+"/csv").status_code,200)
        self.runstage("decisions"); self.runstage("review",{"index":0,"status":"approved","comment":"Checked"})
        self.runstage("monitor"); s=self.runstage("reports")
        self.assertEqual(s["completed"],STAGES)
        for f in ["json","pdf","xlsx"]:
            r=self.c.get(self.p+"/reports/"+f);self.assertEqual(r.status_code,200,r.text[:100]);self.assertGreater(len(r.content),100)
        self.assertEqual(self.c.get(self.p+"/cleaned").status_code,200)
        self.assertEqual(self.c.get(self.p).json()["state"]["results"]["review"]["history"][0]["status"],"approved")
    def test_classification(self):
        self.workflow("classification","demo_classification.csv",{"target":"churn"},[{"age":35,"monthly_usage":70,"tenure_months":5,"plan":"pro"}])
        r=self.c.post(self.p+"/predict-file",files={"file":("batch.csv",b"age,monthly_usage,tenure_months,plan,churn\n35,70,5,pro,yes\n40,25,30,basic,no\n")})
        self.assertEqual(r.status_code,200,r.text); self.assertIn("accuracy",r.json()["state"]["results"]["predict"]["outcomes"])
        self.assertNotIn("monitor",r.json()["state"]["completed"])
        self.assertEqual(self.c.post(self.p+"/sample/demo_regression.csv").status_code,200)
        self.assertEqual(self.c.get(self.p).json()["state"]["completed"],[])
        self.assertEqual(self.c.post(self.p+"/stages/train",json={}).status_code,422)
    def test_regression(self):
        self.workflow("regression","demo_regression.csv",{"target":"revenue"},[{"units":58,"price":15,"region":"north"}])
    def test_forecasting(self):
        self.workflow("forecasting","demo_forecasting.csv",{"target":"sales","date":"date"})
    def test_clustering(self):
        self.workflow("clustering","demo_clustering.csv",{},[{"spend":90,"visits":13}])
    def test_anomaly(self):
        self.workflow("anomaly","demo_anomaly.csv",{},[{"sensor_a":9,"sensor_b":8,"sensor_c":7}])
    def test_formats(self):
        raw=b"x;y\n1;a\n2;b\n3;c\n4;d\n5;e\n"
        self.assertEqual(parse(raw,"sample.csv").shape,(5,2))
        frame=pd.DataFrame({"x":list(range(5)),"y":list("abcde")})
        buf=BytesIO();frame.to_excel(buf,index=False)
        self.assertEqual(parse(buf.getvalue(),"sample.xlsx").shape,(5,2))
        self.assertEqual(parse(frame.to_json(orient="records").encode(),"sample.json").shape,(5,2))
if __name__=="__main__": unittest.main(verbosity=2)
