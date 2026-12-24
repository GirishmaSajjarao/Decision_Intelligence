"""Browser acceptance for the image decision-intelligence workflow."""
import io, os, subprocess, tempfile, time, urllib.request, uuid, zipfile, json
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright, expect

BASE=Path(__file__).resolve().parents[1]
OUT=BASE/"validation_evidence"; OUT.mkdir(exist_ok=True)
env=dict(os.environ,NEXTGEN_DATA_DIR=tempfile.mkdtemp(prefix="df-accept-"),PORT="8773",NEXTGEN_HOST="127.0.0.1")
raw=io.BytesIO()
with zipfile.ZipFile(raw,"w") as z:
    for label,color in [("cats",(255,0,0)),("dogs",(0,0,255))]:
        for i in range(5):
            b=io.BytesIO(); Image.new("RGB",(24,24),color).save(b,format="PNG"); z.writestr(f"{label}/{i}.png",b.getvalue())
zip_path=Path(tempfile.mktemp(suffix=".zip")); zip_path.write_bytes(raw.getvalue())
query=io.BytesIO(); Image.new("RGB",(24,24),(255,0,0)).save(query,format="PNG"); query_path=Path(tempfile.mktemp(suffix=".png")); query_path.write_bytes(query.getvalue())
log_path=OUT/"acceptance_server.log"; log_handle=log_path.open("w")
server=subprocess.Popen([str(BASE/".venv/Scripts/python.exe"),"run.py"],cwd=BASE,env=env,stdout=log_handle,stderr=log_handle)
try:
    for _ in range(100):
        try: urllib.request.urlopen("http://127.0.0.1:8773/api/health",timeout=.2).close(); break
        except Exception: time.sleep(.2)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,args=["--no-sandbox"]); page=browser.new_page(accept_downloads=True,viewport={"width":1440,"height":900})
        page.goto("http://127.0.0.1:8773"); page.get_by_role("button",name="New here? Create account").click()
        page.get_by_label("Email address").fill(f"accept-{uuid.uuid4().hex[:8]}@example.test"); page.get_by_label("Password").fill("acceptance-password"); page.get_by_role("button",name="Register",exact=True).click()
        page.get_by_role("button",name="+ New image project").click(); page.locator("#modal-value").fill("Decision acceptance"); page.get_by_role("button",name="Continue",exact=True).click()
        page.locator("input[type=file]").set_input_files(str(zip_path)); page.get_by_role("button",name="Upload and validate images").click(); expect(page.get_by_text("Total images")).to_be_visible(timeout=30000)
        page.get_by_role("button",name="Start CNN training").click(); expect(page.get_by_text("done")).to_be_visible(timeout=120000)
        page.locator("#image-predict-form input").set_input_files(str(query_path)); page.get_by_role("button",name="Predict image",exact=True).click(); expect(page.locator("#image-prediction")).to_contain_text("confidence",timeout=30000)
        # Use the authenticated browser context API for the decision endpoints; this remains
        # the same isolated browser session and lets assertions cover persisted backend state.
        pid=page.locator("body").get_attribute("data-project-id") or ""
        projects=page.request.get("http://127.0.0.1:8773/api/projects").json(); pid=projects[0]["id"]; root=f"http://127.0.0.1:8773/api/projects/{pid}"
        batch=page.request.post(root+"/image-predict-batch",multipart={"files":{"name":"query.png","mimeType":"image/png","buffer":query.getvalue()}}); assert batch.ok, batch.text()
        def post(path,body):
            r=page.request.post(root+path,data=body); assert r.ok, r.text(); return r.json()
        post("/image-rules",{"fallback_action":"Manual review","rules":[{"predicted_class":"cats","min_probability":0,"action":"Inspect image","priority":5,"human_review":True}]})
        post("/image-rules",{"fallback_action":"Escalate","rules":[{"predicted_class":"cats","min_probability":0,"action":"Inspect updated rule","priority":9,"human_review":True}]})
        decisions=page.request.get(root+"/image-decisions").json()["decisions"]; assert decisions and decisions[0]["action"] in ("Inspect updated rule","Escalate")
        review=post("/image-review",{"decision_id":decisions[0]["id"],"status":"approved","corrected_class":"dogs","comment":"Reviewer correction"})
        assert review["original_prediction"]==decisions[0]["prediction"] and review["corrected_class"]=="dogs"
        monitor=page.request.get(root+"/image-monitor").json(); assert monitor["total_predictions"]>=1 and "reviews" in monitor
        page.goto("http://127.0.0.1:8773"); page.screenshot(path=str(OUT/"decision_rules_review_monitor.png"),full_page=True)
        for fmt in ("pdf","xlsx","json"):
            r=page.request.get(root+f"/reports/{fmt}"); assert r.ok and len(r.body())>100, f"{fmt}: {r.status} {r.text()[:500]}"; (OUT/f"image_acceptance_report.{fmt}").write_bytes(r.body())
        text_path=OUT/"image_acceptance_report.txt"; subprocess.run(["pdftotext",str(OUT/"image_acceptance_report.pdf"),str(text_path)],check=True)
        text=text_path.read_text(errors="ignore"); assert "Executive" in text and "Limitations" in text
        pages=text.count("\f") or 1
        print(f"PASS: 12-step image decision acceptance; PDF pages={pages}; downloads=PDF/XLSX/JSON; original prediction preserved")
        browser.close()
finally:
    server.terminate(); server.wait(timeout=15); log_handle.close(); zip_path.unlink(missing_ok=True); query_path.unlink(missing_ok=True)
