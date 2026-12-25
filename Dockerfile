FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr fonts-dejavu-core fonts-noto-core libreoffice-impress libreoffice-writer && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN python -c "import io,os,shutil,zipfile,requests; data=requests.get('https://pub-dbae765fb25a4114aac1c88b90e94178.r2.dev/v1/translate-en_ar-1_0.argosmodel',timeout=180).content; zipfile.ZipFile(io.BytesIO(data)).extractall('/tmp/argos'); root=next(r for r,d,f in os.walk('/tmp/argos') if 'sentencepiece.model' in f and 'model' in d); shutil.copytree(root,'/app/model')"
COPY app.py .
CMD ["sh","-c","uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000}"]
