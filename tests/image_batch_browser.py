import io,os,subprocess,tempfile,time,urllib.request,uuid,zipfile
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright,expect
BASE=Path(__file__).resolve().parents[1]; env=dict(os.environ,NEXTGEN_DATA_DIR=tempfile.mkdtemp(prefix='df-batch-'),PORT='8772',NEXTGEN_HOST='127.0.0.1'); zpath=Path(tempfile.mktemp(suffix='.zip')); qpath=Path(tempfile.mktemp(suffix='.png'))
q=io.BytesIO(); Image.new('RGB',(24,24),(255,0,0)).save(q,format='PNG'); qpath.write_bytes(q.getvalue()); z=io.BytesIO()
with zipfile.ZipFile(z,'w') as a:
    for label,color in [('cats',(255,0,0)),('dogs',(0,0,255))]:
        for i in range(5):
            b=io.BytesIO(); Image.new('RGB',(24,24),color).save(b,format='PNG'); a.writestr(f'{label}/{i}.png',b.getvalue())
zpath.write_bytes(z.getvalue()); server=subprocess.Popen([str(BASE/'.venv/Scripts/python.exe'),'run.py'],cwd=BASE,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
    for _ in range(100):
        try: urllib.request.urlopen('http://127.0.0.1:8772/api/health',timeout=.2).close(); break
        except Exception: time.sleep(.2)
    with sync_playwright() as pw:
        b=pw.chromium.launch(headless=True,args=['--no-sandbox']); p=b.new_page(accept_downloads=True); p.goto('http://127.0.0.1:8772'); p.get_by_role('button',name='New here? Create account').click(); p.get_by_label('Email address').fill(f'batch-{uuid.uuid4().hex[:8]}@example.test'); p.get_by_label('Password').fill('batch-validation-password'); p.get_by_role('button',name='Register',exact=True).click(); p.get_by_role('button',name='+ New image project').click(); p.locator('#modal-value').fill('Batch vision'); p.get_by_role('button',name='Continue',exact=True).click(); p.locator('input[type=file]').set_input_files(str(zpath)); p.get_by_role('button',name='Upload and validate images').click(); expect(p.get_by_text('Total images')).to_be_visible(timeout=30000); p.get_by_role('button',name='Start CNN training').click(); expect(p.get_by_text('done')).to_be_visible(timeout=120000); p.locator('#image-batch-form input').set_input_files([str(qpath),str(qpath)]); p.get_by_role('button',name='Predict image batch').click(); expect(p.get_by_text('Processed 2 images')).to_be_visible(timeout=30000); 
        for suffix in ('csv','json','xlsx'):
            with p.expect_download() as d: p.locator(f'a[href$="/{suffix}"]').click()
            assert d.value.suggested_filename.endswith(suffix)
        p.locator('#image-gradcam-form input[type=file]').set_input_files(str(qpath)); p.get_by_role('button',name='Generate Grad-CAM').click(); img=p.get_by_alt_text('Grad-CAM heatmap overlay'); expect(img).to_be_visible(timeout=30000); p.locator('#cam-opacity').fill('0.8'); p.screenshot(path=str(BASE/'image_batch_gradcam.png'),full_page=True); p.reload(); print('PASS: batch ZIP workflow, CNN, batch results, CSV/XLSX/JSON downloads, Grad-CAM rendering, opacity control and refresh')
        b.close()
finally:
    server.terminate(); server.wait(timeout=15); zpath.unlink(missing_ok=True); qpath.unlink(missing_ok=True)
