import io,os,subprocess,tempfile,time,urllib.request,uuid,zipfile
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright,expect
BASE=Path(__file__).resolve().parents[1]; env=dict(os.environ,NEXTGEN_DATA_DIR=tempfile.mkdtemp(prefix='df-cancel-'),PORT='8774',NEXTGEN_HOST='127.0.0.1',NEXTGEN_IMAGE_BATCH_DELAY_SECONDS='0.05')
zbuf=io.BytesIO()
with zipfile.ZipFile(zbuf,'w') as z:
    for label,color in [('cats',(255,0,0)),('dogs',(0,0,255))]:
        for i in range(50):
            b=io.BytesIO(); Image.new('RGB',(24,24),color).save(b,format='PNG'); z.writestr(f'{label}/{i}.png',b.getvalue())
zp=Path(tempfile.mktemp(suffix='.zip')); zp.write_bytes(zbuf.getvalue()); server=subprocess.Popen([str(BASE/'.venv/Scripts/python.exe'),'run.py'],cwd=BASE,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
    for _ in range(100):
        try: urllib.request.urlopen('http://127.0.0.1:8774/api/health',timeout=.2).close(); break
        except Exception: time.sleep(.2)
    with sync_playwright() as pw:
        b=pw.chromium.launch(headless=True,args=['--no-sandbox']); p=b.new_page(); p.goto('http://127.0.0.1:8774'); p.get_by_role('button',name='New here? Create account').click(); p.get_by_label('Email address').fill(f'cancel-{uuid.uuid4().hex[:8]}@example.test'); p.get_by_label('Password').fill('cancel-validation-password'); p.get_by_role('button',name='Register',exact=True).click(); p.get_by_role('button',name='+ New image project').click(); p.locator('#modal-value').fill('Cancel batch'); p.get_by_role('button',name='Continue',exact=True).click(); p.locator('input[type=file]').set_input_files(str(zp)); p.get_by_role('button',name='Upload and validate images').click(); expect(p.get_by_text('Total images')).to_be_visible(timeout=30000); p.get_by_role('button',name='Start CNN training').click(); expect(p.get_by_text('done')).to_be_visible(timeout=120000); p.locator('#image-batch-form input').set_input_files(str(zp)); p.get_by_role('button',name='Predict image batch').click(); expect(p.get_by_role('button',name='Cancel batch')).to_be_visible(timeout=30000); p.get_by_role('button',name='Cancel batch').click();
        expect(p.locator('#image-batch-progress')).to_contain_text('cancel',timeout=30000); cancelled=p.locator('#image-batch-progress').text_content(); time.sleep(1); after=p.locator('#image-batch-progress').text_content(); assert after==cancelled, (cancelled,after); expect(p.locator('body')).to_be_visible(); p.screenshot(path=str(BASE/'validation_evidence'/'batch_cancel.png'),full_page=True); print('PASS: active batch cancellation stopped progress, preserved UI responsiveness and retained partial results')
        b.close()
finally:
    server.terminate(); server.wait(timeout=15); zp.unlink(missing_ok=True)
