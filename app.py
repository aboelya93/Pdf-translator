import os, re, tempfile, requests, json, time
from concurrent.futures import ThreadPoolExecutor
import threading
_gemini_lock=threading.Lock(); _last_gemini=0
from fastapi import FastAPI, Request, BackgroundTasks
import pymupdf, arabic_reshaper
from bidi.algorithm import get_display

TOKEN=os.environ['BOT_TOKEN']
API=f'https://api.telegram.org/bot{TOKEN}'
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
app=FastAPI()

_translator=None; _sp=None; _cache={}
def gemini_translate(texts,_retry=0):
    key=os.environ.get('GEMINI_API_KEY')
    if not key: return None
    if len(texts)>40:
        out=[]
        for i in range(0,len(texts),40): out.extend(gemini_translate(texts[i:i+40]))
        return out
    prompt=('Translate these English PDF lines into accurate scientific Arabic. '
      'Use the surrounding lines as context so the Arabic reads continuously. '
      'Return ONLY a JSON array of strings with exactly the same number and order of lines. '
      'Keep DNA, RNA, numbers and units unchanged. Do not add explanations.\n'+json.dumps(texts,ensure_ascii=False))
    global _last_gemini
    with _gemini_lock:
        wait=4-(time.time()-_last_gemini)
        if wait>0: time.sleep(wait)
        _last_gemini=time.time()
    last=None
    for attempt in range(4):
        try:
            r=requests.post('https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent',
              headers={'x-goog-api-key':key,'Content-Type':'application/json'},
              json={'contents':[{'parts':[{'text':prompt}]}],'generationConfig':{'temperature':0.1,'responseMimeType':'application/json'}},timeout=120)
            if r.status_code not in (429,500,502,503) or attempt==3: break
            time.sleep(5*(attempt+1))
        except requests.RequestException as e:
            last=e; time.sleep(2*(attempt+1))
    else: raise last
    if r.status_code!=200: raise RuntimeError(f'Gemini {r.status_code}: {r.text[:250]}')
    text=r.json()['candidates'][0]['content']['parts'][0]['text']
    out=json.loads(text)
    if not isinstance(out,list) or len(out)!=len(texts):
        if _retry<1: return gemini_translate(texts,_retry+1)
        if len(texts)>1:
            mid=len(texts)//2
            return gemini_translate(texts[:mid])+gemini_translate(texts[mid:])
        raise ValueError('Gemini line count mismatch')
    return [str(x).strip() for x in out]

def translate_lines(texts):
    out=gemini_translate(texts)
    if out: return out
    global _translator,_sp
    if _translator is None:
        import ctranslate2, sentencepiece as spm
        _sp=spm.SentencePieceProcessor(model_file='/app/model/sentencepiece.model')
        _translator=ctranslate2.Translator('/app/model/model',device='cpu',compute_type='int8',inter_threads=1,intra_threads=1)
    out=[None]*len(texts); todo=[]
    for i,t in enumerate(texts):
        if t in _cache: out[i]=_cache[t]
        else: todo.append(i)
    for start in range(0,len(todo),32):
        idx=todo[start:start+32]
        toks=[_sp.encode(texts[i],out_type=str) for i in idx]
        results=_translator.translate_batch(toks,beam_size=2,max_decoding_length=256)
        for i,res in zip(idx,results):
            ar=_sp.decode(res.hypotheses[0]).strip(); _cache[texts[i]]=ar; out[i]=ar
    return out

def send(chat_id,text):
    requests.post(API+'/sendMessage',data={'chat_id':chat_id,'text':text},timeout=30)
def send_doc(chat_id,path):
    with open(path,'rb') as f:
        requests.post(API+'/sendDocument',data={'chat_id':chat_id,'caption':'تمت الترجمة تحت كل سطر'},files={'document':f},timeout=120)

def page_lines(page):
    lines=[]
    for b in page.get_text('dict')['blocks']:
        if b.get('type')!=0: continue
        for l in b['lines']:
            text=''.join(s['text'] for s in l['spans']).strip()
            if len(text)>=2 and re.search(r'[A-Za-z]',text):
                lines.append((l['bbox'],text,max(s['size'] for s in l['spans'])))
    return lines

def ocr_lines(page):
    # Render and OCR with word boxes, grouped by block/paragraph/line.
    import pytesseract
    from PIL import Image
    pix=page.get_pixmap(matrix=pymupdf.Matrix(2,2),alpha=False)
    img=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
    data=pytesseract.image_to_data(img,lang='eng',output_type=pytesseract.Output.DICT)
    lines=[]; groups={}
    for i,text in enumerate(data['text']):
        text=text.strip()
        if not text: continue
        key=(data['block_num'][i],data['par_num'][i],data['line_num'][i])
        groups.setdefault(key,[]).append(i)
    split_groups=[]
    for idxs in groups.values():
        idxs=sorted(idxs,key=lambda i:data['left'][i]); cur=[idxs[0]]
        for prev,i in zip(idxs,idxs[1:]):
            if data['left'][i]-(data['left'][prev]+data['width'][prev])>60:
                split_groups.append(cur); cur=[i]
            else: cur.append(i)
        split_groups.append(cur)
    for idxs in split_groups:
        text=' '.join(data['text'][i] for i in idxs).strip()
        if len(text)<2 or not re.search(r'[A-Za-z]',text): continue
        x0=min(data['left'][i] for i in idxs)/2; y0=min(data['top'][i] for i in idxs)/2
        x1=max(data['left'][i]+data['width'][i] for i in idxs)/2; y1=max(data['top'][i]+data['height'][i] for i in idxs)/2
        lines.append(((x0,y0,x1,y1),text,max(10,(y1-y0)*0.8)))
    return lines

def translate_pdf(src,out):
    doc=pymupdf.open(src)
    pages=[]
    for page in doc:
        lines=page_lines(page)
        if sum(len(x[1]) for x in lines)<100:
            lines=ocr_lines(page)
        pages.append(lines)
    with ThreadPoolExecutor(max_workers=2) as ex:
        all_translations=list(ex.map(lambda lines:translate_lines([x[1] for x in lines]),pages))
    for page,lines,translations in zip(doc,pages,all_translations):
        for (bbox,text,size),ar in zip(lines,translations):
            if not ar: continue
            shaped=get_display(arabic_reshaper.reshape(ar))
            fs=max(4.5,min(7.5,size*0.48))
            while fs>3.5 and pymupdf.get_text_length(shaped,fontname='helv',fontsize=fs)>max(90,bbox[2]-bbox[0]):
                fs-=0.25
            page.insert_text((bbox[0],bbox[3]+fs*0.82),shaped,fontfile=FONT,fontname='arabic',fontsize=fs,color=(0,0,0.65))
    doc.save(out,garbage=4,deflate=True)

@app.get('/')
def health(): return {'ok':True,'gemini_key':bool(os.environ.get('GEMINI_API_KEY'))}

@app.get('/gemini-check')
def gemini_check():
    try: return {'ok':True,'result':gemini_translate(['Viruses are obligate cellular parasites.'])}
    except Exception as e: return {'ok':False,'error':str(e)[:400]}

_seen_updates=set()
def process_document(chat,doc):
    send(chat,'استلمت الملف، جاري الترجمة تحت كل سطر...')
    try:
        info=requests.get(API+'/getFile',params={'file_id':doc['file_id']},timeout=30).json()
        url=f"https://api.telegram.org/file/bot{TOKEN}/{info['result']['file_path']}"
        with tempfile.TemporaryDirectory() as td:
            src=os.path.join(td,'in.pdf'); out=os.path.join(td,doc.get('file_name','document.pdf').replace('.pdf','_TRANSLATED.pdf'))
            open(src,'wb').write(requests.get(url,timeout=120).content)
            translate_pdf(src,out); send_doc(chat,out)
    except Exception as e:
        send(chat,'تعذرت الترجمة: '+str(e)[:300])

@app.post('/webhook')
async def webhook(req:Request,bg:BackgroundTasks):
    update=await req.json(); uid=update.get('update_id')
    if uid in _seen_updates: return {'ok':True,'duplicate':True}
    _seen_updates.add(uid)
    if len(_seen_updates)>1000: _seen_updates.clear(); _seen_updates.add(uid)
    msg=update.get('message') or {}; chat=(msg.get('chat') or {}).get('id'); doc=msg.get('document')
    if not chat or not doc: return {'ok':True}
    if not (doc.get('file_name','').lower().endswith('.pdf') or doc.get('mime_type')=='application/pdf'):
        send(chat,'أرسل ملف PDF فقط.'); return {'ok':True}
    bg.add_task(process_document,chat,doc)
    return {'ok':True}
