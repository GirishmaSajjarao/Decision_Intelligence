"""Real Chromium end-to-end smoke; launches an isolated local server."""
import os, subprocess, sys, tempfile, time, urllib.request, shutil
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

BASE=Path(__file__).resolve().parents[1]
env=dict(os.environ,NEXTGEN_DATA_DIR=tempfile.mkdtemp(prefix="nextgen-browser-"),PORT="8769",NEXTGEN_HOST="127.0.0.1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
server=subprocess.Popen([sys.executable,"run.py"],cwd=BASE,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
    for _ in range(100):
        try:
            urllib.request.urlopen("http://127.0.0.1:8769/api/health",timeout=.2).close();break
        except Exception: time.sleep(.2)
    else: raise RuntimeError("Server failed to start.")
    with sync_playwright() as pw:
        executable=os.getenv("CHROMIUM_PATH") or shutil.which("chromium")
        browser=pw.chromium.launch(headless=True,executable_path=executable,args=["--no-sandbox"])
        page=browser.new_page(viewport={"width":1440,"height":900},accept_downloads=True)
        errors=[]; page.on("pageerror",lambda e:errors.append(str(e)))
        page.goto("http://127.0.0.1:8769")
        page.get_by_role("button",name="New here? Create account").click()
        page.get_by_label("Email address").fill("browser@example.test")
        page.get_by_label("Password").fill("browser-test-password")
        page.get_by_role("button",name="Register",exact=True).click()
        expect(page.get_by_role("heading",name="Projects",exact=True)).to_be_visible()
        page.get_by_role("button",name="+ New project").click()
        page.locator("#modal-value").fill("Browser validation")
        page.get_by_role("button",name="Continue",exact=True).click()
        expect(page.get_by_role("heading",name="Dataset upload",exact=True)).to_be_visible()
        for name in ["profile","task","clean","eda","features","train","evaluate","explain","predict","decisions","review","monitor","reports"]:
            expect(page.locator(f'[data-stage="{name}"]')).to_be_disabled()
        page.locator('input[type="file"]').set_input_files(str(BASE/"sample_data"/"demo_classification.csv"))
        page.get_by_role("button",name="Upload & validate").click()
        expect(page.get_by_role("heading",name="Data profiling",exact=True)).to_be_visible()
        expect(page.locator('[data-stage="profile"]')).to_be_enabled()
        expect(page.locator('[data-stage="task"]')).to_be_disabled()
        page.get_by_role("button",name="Analyze dataset").click()
        page.locator('[data-stage="task"]').click()
        page.locator('[name="target"]').select_option("churn")
        page.get_by_role("button",name="Confirm task").click()
        def step(stage,button):
            page.locator(f'[data-stage="{stage}"]').click()
            page.get_by_role("button",name=button,exact=True).click()
            expect(page.get_by_role("heading",name="Computed results")).to_be_visible(timeout=30000)
        step("clean","Apply cleaning");step("eda","Generate EDA");step("features","Build feature plan");step("train","Train & compare models");step("evaluate","Evaluate model");step("explain","Generate explanations")
        page.locator('[data-stage="predict"]').click()
        for k,v in {"age":"35","monthly_usage":"70","tenure_months":"5","plan":"pro"}.items(): page.locator(f'[data-feature="{k}"]').fill(v)
        page.get_by_role("button",name="Predict record").click()
        expect(page.get_by_role("heading",name="Computed results")).to_be_visible()
        step("decisions","Generate recommendations")
        page.locator('[data-stage="review"]').click()
        page.locator('[name="comment"]').fill("Human-reviewed browser test.")
        page.get_by_role("button",name="Save review").click()
        expect(page.get_by_role("heading",name="Computed results")).to_be_visible()
        step("monitor","Run monitoring");step("reports","Generate reports")
        for fmt in ["PDF","JSON","XLSX"]:
            with page.expect_download() as d: page.get_by_role("link",name=fmt,exact=True).click()
            assert d.value.suggested_filename.endswith("."+fmt.lower())
        page.reload()
        expect(page.get_by_role("heading",name="Projects",exact=True)).to_be_visible()
        page.get_by_role("button",name="Open",exact=True).click()
        expect(page.get_by_role("heading",name="Reports",exact=True)).to_be_visible()
        expect(page.get_by_text("13 of 13 downstream stages")).to_be_visible()
        page.get_by_role("button",name="Toggle theme").click()
        assert page.locator("html").get_attribute("data-theme")=="dark"
        page.set_viewport_size({"width":390,"height":844})
        expect(page.get_by_role("heading",name="Reports",exact=True)).to_be_visible()
        assert not errors, errors
        if os.getenv("NEXTGEN_SCREENSHOT"): page.screenshot(path=os.environ["NEXTGEN_SCREENSHOT"],full_page=True)
        browser.close()
        print("PASS: Chromium registration, project creation, all 13 disabled gates, actual upload, all 13 workflow stages, downloads (3), refresh persistence, theme and mobile viewport; 0 JavaScript errors.")
finally:
    server.terminate(); server.wait(timeout=15); shutil.rmtree(env["NEXTGEN_DATA_DIR"],ignore_errors=True)
