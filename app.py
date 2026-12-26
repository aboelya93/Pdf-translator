import os, re, tempfile, requests, json, time, queue, subprocess, shutil
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor
import threading
_gemini_lock=threading.Lock(); _last_gemini=0
from fastapi import FastAPI, Request, BackgroundTasks
import pymupdf, arabic_reshaper
from bidi.algorithm import get_display

TOKEN=os.environ['BOT_TOKEN']
API=f'https://api.telegram.org/bot{TOKEN}'
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FONT_EXPANDED='/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf'
app=FastAPI()
OWNER_ID=int(os.environ.get('OWNER_TELEGRAM_ID','0') or 0)
DAILY_LIMIT=5
_counts={}; _limits={}; _users={}; _admin={}; _joining={}; _pending={}; _job_queue=queue.Queue(); _queue_lock=threading.Lock(); _queued=0
COLORS={'blue':(0,0,0.75),'red':(0.85,0,0),'black':(0,0,0)}
def today(): return (datetime.now(timezone.utc)+timedelta(hours=3)).date().isoformat()
def used(user): return _counts.get((today(),user),0)
def limit(user): return (_users.get(user) or {}).get('limit',_limits.get(user,DAILY_LIMIT))
def allowed(user): return bool(OWNER_ID and user==OWNER_ID) or user in _users
STORAGE_CHAT_ID=int(os.environ.get('STORAGE_CHAT_ID','0') or 0)
def save_users():
    if not STORAGE_CHAT_ID: return
    text='USERS_JSON:'+json.dumps(_users,ensure_ascii=False)
    try:
        chat=requests.get(API+'/getChat',params={'chat_id':STORAGE_CHAT_ID},timeout=30).json().get('result',{})
        pinned=chat.get('pinned_message') or {}
        if pinned.get('message_id'):
            r=requests.post(API+'/editMessageText',data={'chat_id':STORAGE_CHAT_ID,'message_id':pinned['message_id'],'text':text},timeout=30).json()
            if not r.get('ok') and 'message is not modified' not in str(r):
                r=requests.post(API+'/sendMessage',data={'chat_id':STORAGE_CHAT_ID,'text':text},timeout=30).json()
                requests.post(API+'/pinChatMessage',data={'chat_id':STORAGE_CHAT_ID,'message_id':r['result']['message_id']},timeout=30)
        else:
            r=requests.post(API+'/sendMessage',data={'chat_id':STORAGE_CHAT_ID,'text':text},timeout=30).json()
            mid=r['result']['message_id']; requests.post(API+'/pinChatMessage',data={'chat_id':STORAGE_CHAT_ID,'message_id':mid},timeout=30)
    except Exception: pass
def load_users():
    if not STORAGE_CHAT_ID: return
    try:
        chat=requests.get(API+'/getChat',params={'chat_id':STORAGE_CHAT_ID},timeout=30).json().get('result',{})
        text=(chat.get('pinned_message') or {}).get('text','')
        if text.startswith('USERS_JSON:'):
            data=json.loads(text[11:]); _users.update({int(k):v for k,v in data.items()})
    except Exception: pass
def remaining(user): return 'غير محدود' if user==OWNER_ID and OWNER_ID else max(0,limit(user)-used(user))

_translator=None; _sp=None; _cache={}; _key_index=0
def gemini_translate(texts,_retry=0):
    keys=[os.environ.get('GEMINI_API_KEY'),os.environ.get('GEMINI_API_KEY_2'),os.environ.get('GEMINI_API_KEY_3')]; keys=[k for k in keys if k]
    if not keys: return None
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
        wait=1.5-(time.time()-_last_gemini)
        if wait>0: time.sleep(wait)
        _last_gemini=time.time()
    last=None
    models=['gemini-3.5-flash-lite']
    global _key_index
    for key_offset in range(len(keys)):
     key=keys[(_key_index+key_offset)%len(keys)]
     for model in models:
      for attempt in range(4):
        try:
            r=requests.post(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent',
              headers={'x-goog-api-key':key,'Content-Type':'application/json'},
              json={'contents':[{'parts':[{'text':prompt}]}],'generationConfig':{'temperature':0.1,'responseMimeType':'application/json'}},timeout=120)
            if r.status_code==429 or r.status_code not in (500,502,503) or attempt==3: break
            time.sleep(5*(attempt+1))
        except requests.RequestException as e:
            last=e; time.sleep(2*(attempt+1))
      else: raise last
      if r.status_code!=429: break
     if r.status_code!=429:
        _key_index=(_key_index+key_offset)%len(keys); break
    if r.status_code!=200: raise RuntimeError(f'Gemini {r.status_code}: {r.text[:250]}')
    text=r.json()['candidates'][0]['content']['parts'][0]['text']
    try: out=json.loads(text)
    except Exception:
        if _retry<2: return gemini_translate(texts,_retry+1)
        if len(texts)>1:
            mid=len(texts)//2
            return gemini_translate(texts[:mid])+gemini_translate(texts[mid:])
        raise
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

def send(chat_id,text,keyboard=None):
    data={'chat_id':chat_id,'text':text}
    if keyboard: data['reply_markup']=json.dumps({'inline_keyboard':keyboard})
    r=requests.post(API+'/sendMessage',data=data,timeout=30)
    try: return r.json()['result']['message_id']
    except Exception: return None
def send_doc(chat_id,path,caption='By: @Omar_B_Salih'):
    with open(path,'rb') as f:
        r=requests.post(API+'/sendDocument',data={'chat_id':chat_id,'caption':caption},files={'document':f},timeout=120)
    r.raise_for_status()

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

def sign(page):
    text='By: Omar Abo Elya'; w=pymupdf.get_text_length(text,fontname='helv',fontsize=7)
    page.insert_text(((page.rect.width-w)/2,page.rect.height-18),text,fontname='helv',fontsize=7,color=(1,0,0))

def insert_mixed(page,x,y,shaped,fontsize,color):
    shaped=''.join('✓' if 0xE000<=ord(c)<=0xF8FF or c=='\ufffd' else c for c in shaped)
    for seg in re.findall(r'[\u0600-\u06ff\ufb50-\ufdff\ufe70-\ufeff]+|[^\u0600-\u06ff\ufb50-\ufdff\ufe70-\ufeff]+',shaped):
        latin=not re.match(r'[\u0600-\u06ff\ufb50-\ufdff\ufe70-\ufeff]',seg); f=FONT if latin else FONT_EXPANDED
        page.insert_text((x,y),seg,fontfile=f,fontname='latin' if latin else 'arabic',fontsize=fontsize,color=color)
        x+=pymupdf.Font(fontfile=f).text_length(seg,fontsize=fontsize)
    return x

def translate_pdf(src,out,color='blue',mode='preserve'):
    doc=pymupdf.open(src)
    pages=[]
    for page in doc:
        lines=page_lines(page)
        if sum(len(x[1]) for x in lines)<100:
            lines=ocr_lines(page)
        pages.append(lines)
    with ThreadPoolExecutor(max_workers=2) as ex:
        all_translations=list(ex.map(lambda lines:translate_lines([x[1] for x in lines]),pages))
    if mode=='expanded':
        new=pymupdf.open(); arabic_font=pymupdf.Font(fontfile=FONT_EXPANDED); page=None; y=35
        for pno,(lines,translations) in enumerate(zip(pages,all_translations)):
            src_page=doc[pno]; W,H=src_page.rect.width,src_page.rect.height; prev=0
            if page is None: page=new.new_page(width=W,height=H)
            items=sorted(zip(lines,translations),key=lambda x:x[0][0][1])
            def wrap_ar(text):
                words=text.split(); rows=[]; cur=''
                for word in words:
                    trial=(cur+' '+word).strip()
                    if arabic_font.text_length(get_display(arabic_reshaper.reshape(trial)),fontsize=10.5)>W-90 and cur:
                        rows.append(cur); cur=word
                    else: cur=trial
                if cur: rows.append(cur)
                return rows
            for (bbox,text,size),ar in items:
                band_top=min(prev,bbox[1]); band_bottom=max(bbox[3]+2,band_top+1); band_h=band_bottom-band_top
                rows=wrap_ar(ar); need=band_h+len(rows)*15+8
                if y+need>H-35:
                    sign(page); page=new.new_page(width=W,height=H); y=35
                page.show_pdf_page(pymupdf.Rect(0,y,W,y+band_h),doc,pno,clip=pymupdf.Rect(0,band_top,W,band_bottom))
                y+=band_h+12
                for row in rows:
                    shaped=get_display(arabic_reshaper.reshape(row)); insert_mixed(page,45,y,shaped,10.5,COLORS[color]); y+=15
                y+=6; prev=max(prev,band_bottom)
            content_bottom=prev
            for img in src_page.get_image_info(): content_bottom=max(content_bottom,img['bbox'][3])
            for d in src_page.get_drawings():
                if d['rect'].height<H*0.8: content_bottom=max(content_bottom,d['rect'].y1)
            content_bottom=min(H,content_bottom+4)
            if content_bottom>prev+2:
                band_h=content_bottom-prev
                if y+band_h>H-35: sign(page); page=new.new_page(width=W,height=H); y=35
                page.show_pdf_page(pymupdf.Rect(0,y,W,y+band_h),doc,pno,clip=pymupdf.Rect(0,prev,W,content_bottom)); y+=band_h+10
        if page is not None: sign(page)
        new.save(out,garbage=4,deflate=True); return
    for page,lines,translations in zip(doc,pages,all_translations):
        for (bbox,text,size),ar in zip(lines,translations):
            if not ar: continue
            shaped=get_display(arabic_reshaper.reshape(ar))
            fs=max(4.5,min(7.5,size*0.48))
            while fs>3.5 and pymupdf.get_text_length(shaped,fontname='helv',fontsize=fs)>max(90,bbox[2]-bbox[0]):
                fs-=0.25
            tw=pymupdf.get_text_length(shaped,fontname='helv',fontsize=fs)
            page.draw_rect(pymupdf.Rect(bbox[0]-1,bbox[3]-fs*0.15,bbox[0]+tw+2,bbox[3]+fs*1.05),color=(1,1,1),fill=(1,1,1))
            insert_mixed(page,bbox[0],bbox[3]+fs*0.82,shaped,fs,COLORS[color])
        sign(page)
    doc.save(out,garbage=4,deflate=True)

def office_to_pdf(src,out,ext):
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(['soffice','--headless','--convert-to','pdf','--outdir',td,src],check=True,timeout=180,capture_output=True,text=True)
        converted=os.path.join(td,os.path.splitext(os.path.basename(src))[0]+'.pdf')
        shutil.copyfile(converted,out)

@app.on_event('startup')
def setup_webhook():
    load_users()
    base=os.environ.get('RENDER_EXTERNAL_URL','https://pdf-translator-juc1.onrender.com')
    try: requests.post(API+'/setWebhook',data={'url':base+'/webhook','allowed_updates':json.dumps(['message','callback_query'])},timeout=30)
    except Exception: pass

@app.get('/')
def health(): return {'ok':True,'gemini_key':bool(os.environ.get('GEMINI_API_KEY'))}

@app.get('/telegram-check')
def telegram_check():
    try:
        me=requests.get(API+'/getMe',timeout=30).json()
        wh=requests.get(API+'/getWebhookInfo',timeout=30).json()
        return {'ok':me.get('ok'),'username':me.get('result',{}).get('username'),'webhook':wh.get('result',{})}
    except Exception as e: return {'ok':False,'error':str(e)}
@app.get('/gemini-check')
def gemini_check():
    try: return {'ok':True,'result':gemini_translate(['Viruses are obligate cellular parasites.'])}
    except Exception as e: return {'ok':False,'error':str(e)[:400]}

_seen_updates=set()
def process_job(job):
    chat,user,doc,color,mode,status_id=job
    started_id=send(chat,'بدأت ترجمة ملفك الآن.. يرجى الانتظار.. ⏳\nالترجمة قد تستغرق بعض الوقت')
    try:
        info=requests.get(API+'/getFile',params={'file_id':doc['file_id']},timeout=30).json()
        url=f"https://api.telegram.org/file/bot{TOKEN}/{info['result']['file_path']}"
        name=doc.get('file_name','document.pdf'); ext=os.path.splitext(name)[1].lower()
        with tempfile.TemporaryDirectory() as td:
            raw=os.path.join(td,'in'+ext); src=os.path.join(td,'in.pdf')
            out=os.path.join(td,os.path.splitext(name)[0]+'_TRANSLATED.pdf')
            open(raw,'wb').write(requests.get(url,timeout=120).content)
            if ext in ('.docx','.pptx'): office_to_pdf(raw,src,ext)
            else: src=raw
            translate_pdf(src,out,color,mode)
            send_doc(chat,out)
            for mid in (status_id,started_id):
                if mid: requests.post(API+'/deleteMessage',data={'chat_id':chat,'message_id':mid},timeout=30)
        if not (OWNER_ID and user==OWNER_ID): _counts[(today(),user)]=used(user)+1
        if user in _users: _users[user]['total']=_users[user].get('total',0)+1; save_users()
        send(chat,f"تمت الترجمة بنجاح. الملفات المتبقية لك اليوم: {remaining(user)}")
        send(chat,'🔴 ملاحظة: إذا أرسلت ملفاً جديداً، انتظر قليلاً حتى يؤكد البوت استلامه ولا ترسل نسخة أخرى؛')
    except Exception as e:
        if STORAGE_CHAT_ID: send(STORAGE_CHAT_ID,'خطأ ترجمة\nالمستخدم: '+str(user)+'\nالملف: '+str(doc.get('file_name',''))+'\nالخطأ: '+str(e)[:1000])
        send(chat,'هنالك صيانة مؤقتة في النظام، يرجى المحاولة بعد 10 دقائق.\nللتواصل عند الحاجة: @Omar_B_Salih'+f"\nلم تُحسب هذه المحاولة. المتبقي اليوم: {remaining(user)}")

def queue_worker():
    global _queued
    while True:
        job=_job_queue.get()
        try: process_job(job)
        finally:
            with _queue_lock: _queued-=1
            _job_queue.task_done()
threading.Thread(target=queue_worker,daemon=True).start()

def panel(chat,text='لوحة تحكم البوت',rows=None):
    base=[[{'text':'المستخدمون الحاليون','callback_data':'admin:users'}],[{'text':'إضافة مستخدم جديد','callback_data':'admin:add'}],[{'text':'تعديل مستخدم','callback_data':'admin:edit'}],[{'text':'حذف مستخدم','callback_data':'admin:delete'}],[{'text':'إغلاق','callback_data':'admin:close'}]]
    return send(chat,text,rows or base)
def back_rows(): return [[{'text':'رجوع','callback_data':'admin:home'},{'text':'إغلاق','callback_data':'admin:close'}]]
def user_rows(action):
    return [[{'text':f"{v['name']} | {uid} | {v['limit']}",'callback_data':f'admin:{action}:{uid}'}] for uid,v in _users.items()]+back_rows()

@app.post('/webhook')
async def webhook(req:Request):
    global _queued
    update=await req.json(); uid=update.get('update_id'); load_users()
    if uid in _seen_updates: return {'ok':True,'duplicate':True}
    _seen_updates.add(uid)
    if len(_seen_updates)>1000: _seen_updates.clear(); _seen_updates.add(uid)
    cb=update.get('callback_query')
    if cb:
        requests.post(API+'/answerCallbackQuery',data={'callback_query_id':cb['id']},timeout=30)
        chat=cb['message']['chat']['id']; user=cb['from']['id']; data=cb.get('data','')
        requests.post(API+'/deleteMessage',data={'chat_id':chat,'message_id':cb['message']['message_id']},timeout=30)
        if data=='join':
            _joining[chat]=send(chat,'اكتب اسمك الكامل لطلب الانضمام:')
            return {'ok':True}
        if data.startswith('admin:') and OWNER_ID and user==OWNER_ID:
            parts=data.split(':'); action=parts[1]
            if action=='close': _admin.pop(chat,None); return {'ok':True}
            if action=='home': _admin.pop(chat,None); panel(chat); return {'ok':True}
            if action=='users':
                txt='لا يوجد مستخدمون مضافون بعد.' if not _users else '\n'.join(f"{v['name']} | {uid} | المحاولات اليومية: {v['limit']} | ترجم اليوم: {used(uid)} | مجموع ما ترجم: {v.get('total',0)}" for uid,v in _users.items())
                panel(chat,txt,back_rows()); return {'ok':True}
            if action=='add': _admin[chat]={'step':'add_name'}; _admin[chat]['prompt_id']=panel(chat,'اكتب اسم المستخدم الجديد:',back_rows()); return {'ok':True}
            if action in ('edit','delete') and len(parts)==2:
                panel(chat,'اختر المستخدم:' if _users else 'لا يوجد مستخدمون مضافون بعد.',user_rows(action)); return {'ok':True}
            if action=='delete' and len(parts)==3:
                target=int(parts[2]); old=_users.pop(target,None)
                save_users()
                panel(chat,f"تم حذف {old['name'] if old else target} وإيقاف البوت عنه."); return {'ok':True}
            if action=='edit' and len(parts)==3:
                target=int(parts[2]); panel(chat,f"تعديل {_users[target]['name']}:",[[{'text':'الاسم','callback_data':f'admin:editname:{target}'}],[{'text':'المعرف','callback_data':f'admin:editid:{target}'}],[{'text':'عدد المحاولات','callback_data':f'admin:editlimit:{target}'}]]+back_rows()); return {'ok':True}
            if action in ('editname','editid') and len(parts)==3:
                _admin[chat]={'step':action,'target':int(parts[2])}; _admin[chat]['prompt_id']=panel(chat,'اكتب الاسم الجديد:' if action=='editname' else 'اكتب المعرف الجديد:',back_rows()); return {'ok':True}
            if action=='editlimit' and len(parts)==3:
                target=int(parts[2]); rows=[[{'text':str(i),'callback_data':f'admin:setlimit:{target}:{i}'} for i in range(1,6)],[{'text':str(i),'callback_data':f'admin:setlimit:{target}:{i}'} for i in range(6,11)]]+back_rows()
                panel(chat,'اختر عدد المحاولات اليومية:',rows); return {'ok':True}
            if action=='setlimit' and len(parts)==4:
                target=int(parts[2]); value=int(parts[3])
                if _admin.get(chat,{}).get('step')=='add_limit':
                    name=_admin[chat]['name']; _users[target]={'name':name,'limit':value}; _admin.pop(chat,None)
                    send(target,'تمت الموافقة على استخدامك للبوت. يمكنك الآن إرسال ملف PDF أو DOCX أو PPTX للترجمة.')
                    save_users(); panel(chat,f'تمت إضافة {name} بعدد محاولات يومية {value}، وأُرسل له إشعار الموافقة.')
                else:
                    _users[target]['limit']=value; save_users(); panel(chat,f"تم تغيير عدد محاولات {_users[target]['name']} إلى {value}.")
                return {'ok':True}
            return {'ok':True}
        if data.startswith('setlimit:') and OWNER_ID and user==OWNER_ID:
            _,target,value=data.split(':'); target=int(target); value=int(value); _limits[target]=value
            send(chat,f'تم تغيير عدد المحاولات اليومية للمستخدم {target} إلى {value}.'); return {'ok':True}
        if data=='cancel': _pending.pop(chat,None); send(chat,'تم إلغاء الترجمة.'); return {'ok':True}
        job=_pending.get(chat)
        if not job: send(chat,'انتهت صلاحية هذا الاختيار، أعد إرسال الملف.'); return {'ok':True}
        if data.startswith('color:'):
            job['color']=data.split(':')[1]
            send(chat,'هل تريد الحفاظ على تقسيم الصفحة الأصلي مع ترجمة مصغرة تحافظ على السياق، أم توسيع الصفحات وكتابة أكبر مع توسيع المسافات وتغيير التقسيم؟',
              [[{'text':'الحفاظ على التنسيق الأصلي ⭐','callback_data':'mode:preserve'}],
               [{'text':'توسيع الصفحات وكتابة أكبر','callback_data':'mode:expanded'}],[{'text':'إلغاء','callback_data':'cancel'}]])
        elif data.startswith('mode:'):
            job['mode']=data.split(':')[1]; _pending.pop(chat,None)
            with _queue_lock:
                _queued+=1; pos=_queued
            if pos>1: status_id=send(chat,f'يوجد {pos-1} عملية قبلك في قائمة الانتظار. دورك رقم {pos}، انتظر من فضلك وسنبدأ تلقائياً.')
            else: status_id=None
            _job_queue.put((chat,user,job['doc'],job['color'],job['mode'],status_id))
        return {'ok':True}
    msg=update.get('message') or {}; chat=(msg.get('chat') or {}).get('id'); user=(msg.get('from') or {}).get('id'); doc=msg.get('document'); text=(msg.get('text') or '').strip()
    if not chat: return {'ok':True}
    if text in ('storageid','/storageid'): send(chat,f'معرف هذه المحادثة للتخزين هو: {chat}'); return {'ok':True}
    if OWNER_ID and user==OWNER_ID and text in ('تحكم','/admin'):
        requests.post(API+'/deleteMessage',data={'chat_id':chat,'message_id':msg['message_id']},timeout=30); panel(chat); return {'ok':True}
    if OWNER_ID and user==OWNER_ID and chat in _admin and text:
        st=_admin[chat]; requests.post(API+'/deleteMessage',data={'chat_id':chat,'message_id':msg['message_id']},timeout=30)
        if st.get('prompt_id'): requests.post(API+'/deleteMessage',data={'chat_id':chat,'message_id':st['prompt_id']},timeout=30)
        if st['step']=='add_name': st.update(step='add_id',name=text); st['prompt_id']=panel(chat,'اكتب معرف Telegram للمستخدم:',back_rows())
        elif st['step']=='add_id':
            if not text.isdigit(): panel(chat,'المعرف يجب أن يكون أرقاماً فقط. اكتبه مرة أخرى:',back_rows())
            else:
                st.update(step='add_limit',target=int(text)); rows=[[{'text':str(i),'callback_data':f"admin:setlimit:{text}:{i}"} for i in range(1,6)],[{'text':str(i),'callback_data':f"admin:setlimit:{text}:{i}"} for i in range(6,11)]]+back_rows(); panel(chat,'اختر عدد المحاولات اليومية:',rows)
        elif st['step']=='editname': _users[st['target']]['name']=text; save_users(); _admin.pop(chat,None); panel(chat,'تم تعديل الاسم.')
        elif st['step']=='editid':
            if not text.isdigit(): panel(chat,'المعرف يجب أن يكون أرقاماً فقط. اكتبه مرة أخرى:',back_rows())
            else:
                old=st['target']; _users[int(text)]=_users.pop(old); save_users(); _admin.pop(chat,None); panel(chat,'تم تعديل المعرف.')
        return {'ok':True}
    if text.lower().strip('/') in ('myid','id','معرفي'): send(chat,f'معرفك في Telegram هو: {user}'); return {'ok':True}
    if text.startswith(('/start','/remaining')):
        if not allowed(user): send(chat,'هذا البوت خاص بالمستخدمين المعتمدين فقط.',[[{'text':'انضمام','callback_data':'join'}]])
        else: send(chat,f'أرسل ملف PDF أو DOCX أو PPTX وسأترجمه تحت كل سطر وأعيده PDF.\nالملفات المتبقية لك اليوم: {remaining(user)}')
        return {'ok':True}
    if chat in _joining and text and not allowed(user):
        prompt_id=_joining.pop(chat)
        for mid in (prompt_id,msg['message_id']):
            if mid: requests.post(API+'/deleteMessage',data={'chat_id':chat,'message_id':mid},timeout=30)
        send(chat,'طلبك قيد المعالجة. سيصلك إشعار من البوت عند الموافقة.')
        if STORAGE_CHAT_ID: send(STORAGE_CHAT_ID,f'طلب انضمام جديد\nالاسم: {text}\nالمعرف: {user}')
        return {'ok':True}
    if not doc: return {'ok':True}
    if not allowed(user):
        send(chat,'هذا البوت خاص بالمستخدمين المعتمدين فقط.',[[{'text':'انضمام','callback_data':'join'}]]); return {'ok':True}
    name=doc.get('file_name','').lower()
    if not name.endswith(('.pdf','.docx','.pptx')):
        send(chat,'أرسل ملف PDF أو DOCX أو PPTX فقط.'); return {'ok':True}
    if not (OWNER_ID and user==OWNER_ID) and used(user)>=limit(user):
        send(chat,f'وصلت إلى حد {limit(user)} ملفات مترجمة اليوم. حاول غداً.'); return {'ok':True}
    _pending[chat]={'doc':doc}
    send(chat,f'استلمت الملف. المتبقي لك اليوم قبل الترجمة: {remaining(user)}\nاختر لون خط الترجمة:',
      [[{'text':'⚫ أسود','callback_data':'color:black'},{'text':'🔴 أحمر','callback_data':'color:red'},{'text':'🔵 أزرق','callback_data':'color:blue'}],[{'text':'إلغاء','callback_data':'cancel'}]])
    return {'ok':True}
