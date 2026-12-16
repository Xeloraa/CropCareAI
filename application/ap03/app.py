from pathlib import Path
import io,sqlite3,os,datetime,csv,json
from weather import PLACES,forecast
from contextlib import closing
from contextlib import asynccontextmanager
from fastapi import FastAPI,UploadFile,File,HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import Response
from pydantic import BaseModel,Field
from PIL import Image,ImageOps,UnidentifiedImageError
import torch
from model import DISEASES,transform,load_checkpoint
from calibrated import load_research_archive, screen_outputs
ROOT=Path(__file__).resolve().parent
DB=Path(os.getenv('CROPCARE_DB',str(ROOT/'observations.sqlite')))
CHECKPOINT=Path(os.getenv('CROPCARE_MODEL',str(ROOT/'models/cropcare.pt')))
Image.MAX_IMAGE_PIXELS=20_000_000

def db():
    c=sqlite3.connect(DB);c.row_factory=sqlite3.Row;return c

def init():
    with db() as c:c.execute('CREATE TABLE IF NOT EXISTS observations(id INTEGER PRIMARY KEY,township TEXT NOT NULL,label TEXT NOT NULL,source TEXT NOT NULL,created TEXT NOT NULL)')

@asynccontextmanager
async def lifespan(app):
    init();app.state.model=None;app.state.model_error=None
    if CHECKPOINT.exists():
        try:app.state.model=(load_research_archive(CHECKPOINT) if CHECKPOINT.suffix.lower()=='.zip' else load_checkpoint(CHECKPOINT))
        except Exception:app.state.model_error='Model could not be loaded; inspect the checkpoint locally.'
    yield
app=FastAPI(title='CropCare AI',version='2.4.0',lifespan=lifespan)
@app.get('/api/status')
def status():
    ck=app.state.model[1] if app.state.model is not None else {}
    return {'model_ready':app.state.model is not None,'error':app.state.model_error,'labels':DISEASES,'experiment':ck.get('experiment'),'threshold':ck.get('threshold'),'calibration_scope':ck.get('calibration_scope')}
@app.post('/api/predict')
def predict(file:UploadFile=File(...)):
    raw=file.file.read(8*1024*1024+1)
    if len(raw)>8*1024*1024:raise HTTPException(413,'Image exceeds 8 MB')
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in ('JPEG','PNG','WEBP') or im.width*im.height>20_000_000:raise ValueError()
            img=ImageOps.exif_transpose(im).convert('RGB')
    except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError):raise HTTPException(400,'Choose a valid JPEG, PNG or WebP under 20 megapixels')
    if app.state.model is None:raise HTTPException(503,'No trained CropCare model installed. No prediction generated.')
    net,ck=app.state.model
    try:
        with torch.inference_mode():
            d,v,a=net(transform()(img).unsqueeze(0))
            return screen_outputs(d,v,a,ck)
    except (ValueError,RuntimeError):
        raise HTTPException(503,'Screening unavailable; no diagnosis generated.')
class Observation(BaseModel):
    township:str=Field(min_length=1,max_length=80)
    label:str
    consent:bool=False
@app.post('/api/observations',status_code=201)
def record(o:Observation):
    if not o.consent:raise HTTPException(400,'Consent required')
    if not o.township.strip() or o.label not in DISEASES+['unknown']:raise HTTPException(400,'Invalid observation')
    with db() as c:c.execute('INSERT INTO observations(township,label,source,created) VALUES(?,?,?,?)',(o.township.strip(),o.label,'self_reported',datetime.datetime.now(datetime.timezone.utc).isoformat()))
    return {'saved':True}
@app.get('/api/observations')
def observations():
    with db() as c:return {'counts':[dict(r) for r in c.execute('SELECT township,label,COUNT(*) AS count FROM observations GROUP BY township,label ORDER BY count DESC,township')],'disclaimer':'Local, self-reported observations, not verified outbreaks or prevalence estimates.'}
@app.get('/api/weather/places')
def weather_places():return {'places':[{'id':k,'name':v[0]} for k,v in PLACES.items()]}
@app.get('/api/weather/{place}')
def weather(place:str):
    if place not in PLACES:raise HTTPException(404,'Unknown forecast area')
    try:return forecast(place)
    except (OSError,ValueError,KeyError,TypeError):raise HTTPException(503,'Forecast unavailable. No forecast was generated.')
@app.get('/api/history')
def history():
    with closing(db()) as c:return {'observations':[dict(r) for r in c.execute('SELECT id,township,label,created FROM observations ORDER BY id DESC LIMIT 100')]}
@app.delete('/api/history/{observation_id}')
def delete_observation(observation_id:int):
    with closing(db()) as c:
        with c:result=c.execute('DELETE FROM observations WHERE id=?',(observation_id,))
    if result.rowcount!=1:raise HTTPException(404,'Observation not found')
    return {'deleted':True}
@app.get('/api/trends')
def trends():
    # Counts by Myanmar local date, not disease incidence. Missing reports are not negative cases.
    now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=6,minutes=30))).date()
    start=now-datetime.timedelta(days=27)
    with closing(db()) as c:
        rows=c.execute("SELECT date(created,'+6 hours','+30 minutes') AS day, COUNT(*) AS count FROM observations WHERE date(created,'+6 hours','+30 minutes')>=? GROUP BY day",(start.isoformat(),)).fetchall()
    by={r['day']:r['count'] for r in rows}
    return {'days':[{'date':(start+datetime.timedelta(days=i)).isoformat(),'count':by.get((start+datetime.timedelta(days=i)).isoformat(),0)} for i in range(28)],'note':'Report volume only; not disease incidence, prevalence or outbreak prediction.'}
@app.get('/api/export.csv')
def export_csv():
    def safe(v):
        s=str(v)
        return "'"+s if s.startswith(('=','+','-','@','\t','\r','\n')) else s
    buf=io.StringIO();w=csv.writer(buf);w.writerow(['township','label','source','created'])
    with closing(db()) as c:
        for r in c.execute('SELECT township,label,source,created FROM observations ORDER BY id'):
            w.writerow([safe(v) for v in r])
    return Response(content=buf.getvalue(),media_type='text/csv',headers={'Content-Disposition':'attachment; filename="cropcare-observations.csv"'})
@app.get('/api/directory/{place}')
def directory(place:str):
    if place not in PLACES:raise HTTPException(404,'Unknown directory area')
    # Local operator-reviewed general agricultural support contacts. No live inventory or treatment claims.
    path=ROOT/'directory.json'
    try:
        rows=json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(rows,list):raise ValueError()
        result=[]
        for r in rows:
            if not isinstance(r,dict) or r.get('place')!=place:continue
            if not all(isinstance(r.get(k),str) and r[k].strip() for k in ['name','service','source','reviewed_date']):continue
            try:datetime.date.fromisoformat(r['reviewed_date'])
            except ValueError:continue
            result.append({k:r[k] for k in ['name','service','source','reviewed_date']})
    except (OSError,ValueError,TypeError):raise HTTPException(503,'Directory unavailable')
    return {'entries':result,'note':'Operator-reviewed directory only; not independently verified, no stock information.'}
app.mount('/', StaticFiles(directory=ROOT/'static',html=True),name='ui')
