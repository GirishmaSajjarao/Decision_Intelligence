import io, os, subprocess, tempfile, time, urllib.request, zipfile, uuid
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright, expect
BASE=Path(__file__).resolve().parents[1]; env=dict(os.environ,NEXTGEN_DATA_DIR=tempfile.mkdtemp(prefix='decisionflow-image-'),PORT='8771',NEXTGEN_HOST='127.0.0.1')
raw=io.BytesIO()
with zipfile.ZipFile(raw,'w') as z:
    for label,color in [('cats',(255,0,0)),('dogs',(0,0,255))]:
        for i in range(5):
            b=io.BytesIO(); Image.new('RGB',(24,24),color).save(b,format='PNG'); z.writestr(f'{label}/{i}.png',b.getvalue())
zip_path=Path(tempfile.mktemp(suffix='.zip')); zip_path.write_bytes(raw.getvalue())
query_path=Path(tempfile.mktemp(suffix='.png')); qb=io.BytesIO(); Image.new('RGB',(24,24),(255,0,0)).save(qb,format='PNG'); query_path.write_bytes(qb.getvalue())
server=subprocess.Popen([str(BASE/'.venv/Scripts/python.exe'),'run.py'],cwd=BASE,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
    for _ in range(100):
        try: urllib.request.urlopen('http://127.0.0.1:8771/api/health',timeout=.2).close(); break
        except Exception: time.sleep(.2)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,args=['--no-sandbox']); page=browser.new_page(viewport={'width':1440,'height':900})
        page.goto('http://127.0.0.1:8771'); page.get_by_role('button',name='New here? Create account').click(); page.get_by_label('Email address').fill(f'image-{uuid.uuid4().hex[:8]}@example.test'); page.get_by_label('Password').fill('image-validation-password'); page.get_by_role('button',name='Register',exact=True).click(); expect(page.get_by_role('heading',name='Projects',exact=True)).to_be_visible()
        page.get_by_role('button',name='+ New image project').click(); page.locator('#modal-value').fill('Vision demo'); page.get_by_role('button',name='Continue',exact=True).click(); expect(page.get_by_role('heading',name='Dataset upload')).to_be_visible(); page.locator('input[type=file]').set_input_files(str(zip_path)); page.get_by_role('button',name='Upload and validate images').click(); expect(page.get_by_text('Total images')).to_be_visible(timeout=30000); expect(page.get_by_role('cell',name='cats',exact=True)).to_be_visible(); expect(page.get_by_role('cell',name='dogs',exact=True)).to_be_visible(); page.screenshot(path=str(BASE/'image_workspace.png'),full_page=True); page.get_by_role('button',name='Start CNN training').click(); expect(page.get_by_text('Current status:')).to_be_visible(timeout=30000); page.reload(); page.get_by_role('button',name='Open',exact=True).click(); expect(page.get_by_text('Current status:')).to_be_visible(timeout=30000); expect(page.get_by_text('done')).to_be_visible(timeout=120000); page.screenshot(path=str(BASE/'image_training.png'),full_page=True); page.locator('#image-predict-form input').set_input_files(str(query_path)); page.get_by_role('button',name='Predict image',exact=True).click(); expect(page.locator('#image-prediction')).to_contain_text('confidence',timeout=30000); page.screenshot(path=str(BASE/'image_prediction.png'),full_page=True); print('PASS: image project, ZIP upload, profile, gallery, CNN training, refresh persistence, completion and inference')
        browser.close()
finally:
    server.terminate(); server.wait(timeout=15); zip_path.unlink(missing_ok=True); query_path.unlink(missing_ok=True)
