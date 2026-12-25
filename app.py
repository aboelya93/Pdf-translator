import os, re, tempfile, requests
from fastapi import FastAPI, Request
import pymupdf, arabic_reshaper
from bidi.algorithm import get_display

TOKEN=os.environ['BOT_TOKEN']
API=f'https://api.telegram.org/bot{TOKEN}'
FONT='/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf'
app=FastAPI()

_translator=None; _sp=None; _cache={}
def translate_lines(texts):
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
    for idxs in groups.values():
        text=' '.join(data['text'][i] for i in idxs).strip()
        if len(text)<2 or not re.search(r'[A-Za-z]',text): continue
        x0=min(data['left'][i] for i in idxs)/2; y0=min(data['top'][i] for i in idxs)/2
        x1=max(data['left'][i]+data['width'][i] for i in idxs)/2; y1=max(data['top'][i]+data['height'][i] for i in idxs)/2
        lines.append(((x0,y0,x1,y1),text,max(10,(y1-y0)*0.8)))
    return lines

def translate_pdf(src,out):
    doc=pymupdf.open(src)
    for page in doc:
        lines=page_lines(page)
        if sum(len(x[1]) for x in lines)<100:
            lines=ocr_lines(page)
        translations=translate_lines([x[1] for x in lines])
        for (bbox,text,size),ar in zip(lines,translations):
            if not ar: continue
            shaped=get_display(arabic_reshaper.reshape(ar))
            fs=max(4.5,min(7.5,size*0.48))
            while fs>3.5 and pymupdf.get_text_length(shaped,fontname='helv',fontsize=fs)>max(90,bbox[2]-bbox[0]):
                fs-=0.25
            page.insert_text((bbox[0],bbox[3]+fs*0.82),shaped,fontfile=FONT,fontname='arabic',fontsize=fs,color=(0,0,0.65))
    doc.save(out,garbage=4,deflate=True)

@app.get('/')
def health(): return {'ok':True}

@app.post('/webhook')
async def webhook(req:Request):
    update=await req.json(); msg=update.get('message') or {}; chat=(msg.get('chat') or {}).get('id'); doc=msg.get('document')
    if not chat or not doc: return {'ok':True}
    if not (doc.get('file_name','').lower().endswith('.pdf') or doc.get('mime_type')=='application/pdf'):
        send(chat,'أرسل ملف PDF فقط.'); return {'ok':True}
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
    return {'ok':True}
