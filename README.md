# Telegram PDF line translator
Cloud Python bot: preserves each original PDF page, extracts selectable text lines with coordinates, falls back to Tesseract OCR for scanned pages, translates English to Arabic offline with Argos, and inserts small blue Arabic under each original line.
Deploy as a Docker web service (Render/Hugging Face/Oracle), set BOT_TOKEN secret, then set Telegram webhook to https://YOUR-SERVICE/webhook.
