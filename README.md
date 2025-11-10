```markdown
# Fake News Detector (DistilBERT + FastAPI + Streamlit)

Quick start (Windows PowerShell):

1. Create & activate venv
   python -m venv venv
   .\venv\Scripts\Activate.ps1

2. Install dependencies
   .\venv\Scripts\python -m pip install --upgrade pip setuptools wheel
   .\venv\Scripts\python -m pip install -r requirements.txt

3. Place dataset files
   Put True.csv and Fake.csv into ./data/

4. Train (optional if you already have ./model)
   .\venv\Scripts\python train.py --data_dir ./data --output_dir ./model --epochs 3 --batch_size 8

5. Run backend
   .\venv\Scripts\python -m uvicorn main:app --reload --port 8000

6. Run frontend (new terminal)
   .\venv\Scripts\python -m streamlit run app.py

Notes:
- If newspaper3k raises an error about lxml.html.clean, the requirements include lxml_html_clean. If install fails, the backend will fall back to BeautifulSoup extraction.
- If tokenizer or model files are missing in ./model, main.py will try to fall back to 'distilbert-base-uncased' to keep the API running (predictions will be from the base model until you save your fine-tuned files).
- To resume interrupted training, use --resume_from_checkpoint with a .pt checkpoint saved in ./model or a HF-style folder.

Files:
- train.py : training with checkpointing and resume
- main.py  : FastAPI backend
- app.py   : Streamlit frontend
- requirements.txt : packages

```