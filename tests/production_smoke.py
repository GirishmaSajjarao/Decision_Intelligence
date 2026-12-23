import os, time, uuid
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

BASE=Path(__file__).resolve().parents[1]
URL=os.getenv("NEXTGEN_PROD_URL","https://nextgen-ai-nba.onrender.com")
email=f"prod-validation-{uuid.uuid4().hex[:10]}@example.test"
shots=BASE/"production_screenshots"; shots.mkdir(exist_ok=True)
with sync_playwright() as pw:
    browser=pw.chromium.launch(headless=True,args=["--no-sandbox"])
    page=browser.new_page(viewport={"width":1440,"height":900},accept_downloads=True)
    errors=[]; page.on("pageerror",lambda e:errors.append("JS: "+str(e)))
    page.on("console",lambda m: errors.append("console: "+m.text) if m.type=="error" else None)
    page.goto(URL,wait_until="domcontentloaded",timeout=60000)
    page.screenshot(path=str(shots/"production-desktop-auth.png"),full_page=True)
    page.get_by_role("button",name="New here? Create account").click()
    page.get_by_label("Email address").fill(email); page.get_by_label("Password").fill("production-validation-password")
    page.get_by_role("button",name="Register",exact=True).click(); expect(page.get_by_role("heading",name="Projects",exact=True)).to_be_visible(timeout=30000)
    page.get_by_role("button",name="+ New project").click(); page.locator("#modal-value").fill("Production validation"); page.get_by_role("button",name="Continue",exact=True).click()
    expect(page.get_by_role("heading",name="Dataset upload",exact=True)).to_be_visible(); page.screenshot(path=str(shots/"production-desktop-upload.png"),full_page=True)
    for name in ["profile","task","clean","eda","features","train","evaluate","explain","predict","decisions","review","monitor","reports"]: expect(page.locator(f'[data-stage="{name}"]')).to_be_disabled()
    page.locator('input[type="file"]').set_input_files(str(BASE/"sample_data"/"demo_classification.csv")); page.get_by_role("button",name="Upload & validate").click(); expect(page.get_by_role("heading",name="Data profiling",exact=True)).to_be_visible(timeout=30000)
    def step(stage,button):
        page.locator(f'[data-stage="{stage}"]').click(); page.get_by_role("button",name=button,exact=True).click(); expect(page.get_by_role("heading",name="Computed results")).to_be_visible(timeout=60000)
    step("profile","Analyze dataset"); page.locator('[data-stage="task"]').click(); page.locator('[name="target"]').select_option("churn"); page.get_by_role("button",name="Confirm task").click()
    step("clean","Apply cleaning"); step("eda","Generate EDA"); page.screenshot(path=str(shots/"production-eda.png"),full_page=True); step("features","Build feature plan"); step("train","Train & compare models"); page.screenshot(path=str(shots/"production-training.png"),full_page=True); step("evaluate","Evaluate model"); page.screenshot(path=str(shots/"production-evaluation.png"),full_page=True); step("explain","Generate explanations"); step("predict","Predict record"); step("decisions","Generate recommendations"); step("review","Save review"); step("monitor","Run monitoring"); page.locator('[data-stage="reports"]').click(); page.get_by_role("button",name="Generate reports",exact=True).click(); expect(page.get_by_role("heading",name="Computed results")).to_be_visible(timeout=30000)
    for f in ["pdf","json","xlsx"]:
        with page.expect_download(timeout=30000) as d: page.locator(f'a[href$="/reports/{f}"]').click()
        d.value.save_as(str(shots/f"production-report.{f}"))
    page.set_viewport_size({"width":390,"height":844}); page.screenshot(path=str(shots/"production-mobile.png"),full_page=True)
    page.reload(); page.get_by_role("button",name="Open",exact=True).click(); expect(page.get_by_role("heading",name="Reports",exact=True)).to_be_visible(timeout=30000)
    page.get_by_role("button",name="Delete project",exact=True).click(); page.get_by_role("button",name="Delete",exact=True).click(); expect(page.get_by_role("heading",name="Projects",exact=True)).to_be_visible(timeout=30000)
    print({"url":URL,"account":email,"screenshots":len(list(shots.glob("production-*.png"))),"downloads":3,"js_errors":errors})
    browser.close()
