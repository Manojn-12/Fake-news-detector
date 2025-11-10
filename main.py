"""
main.py
FastAPI backend for predictions. Robust loading of tokenizer/model and URL extraction fallback.
"""
import os
import re
import torch
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import requests
from bs4 import BeautifulSoup
import warnings
warnings.filterwarnings('ignore')

app = FastAPI(title="Fake News Detection API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

class PredictionRequest(BaseModel):
    text: Optional[str] = None
    url: Optional[str] = None

class PredictionResponse(BaseModel):
    label: str
    confidence: float
    reason: str

model = None
tokenizer = None
device = None

def find_model_folder(base_path: str = "./model") -> Optional[str]:
    if not os.path.exists(base_path):
        return None
    best_dir = os.path.join(base_path, "best_model")
    if os.path.isdir(best_dir):
        return best_dir
    for root, dirs, files in os.walk(base_path):
        if "pytorch_model.bin" in files or "model.safetensors" in files:
            return root
    return base_path

def load_model():
    global model, tokenizer, device
    model_base = "./model"
    model_folder = find_model_folder(model_base)
    if model_folder is None:
        raise FileNotFoundError(f"Model directory {model_base} not found. Train the model first.")
    print(f"🔎 Loading model from: {model_folder}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        tokenizer = DistilBertTokenizerFast.from_pretrained(model_folder)
        print("✅ Tokenizer loaded from model folder.")
    except Exception as e:
        print("⚠️ Tokenizer not found in model folder:", e)
        print("ℹ️ Falling back to 'distilbert-base-uncased' tokenizer.")
        tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')
    try:
        model = DistilBertForSequenceClassification.from_pretrained(model_folder)
        model.to(device)
        model.eval()
        print("✅ Model loaded from model folder.")
    except Exception as e:
        print("⚠️ Failed to load fine-tuned model:", e)
        print("ℹ️ Falling back to base 'distilbert-base-uncased' model (unfine-tuned).")
        model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)
        model.to(device)
        model.eval()
    print(f"Model ready on {device}")

def extract_text_from_url(url: str) -> str:
    if not url or not isinstance(url, str):
        raise HTTPException(status_code=400, detail="Invalid URL provided.")
    Article = None
    try:
        from newspaper import Article
    except Exception:
        Article = None
    if Article is not None:
        try:
            article = Article(url)
            article.download()
            article.parse()
            text = (article.title or "") + " " + (article.text or "")
            if len(text.strip()) > 100:
                return text.strip()
        except Exception:
            pass
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')
        for script in soup(["script", "style", "noscript"]):
            script.decompose()
        article_tags = []
        for tag_name in ['article', 'main', 'section', 'div']:
            article_tags.extend(soup.find_all(tag_name))
        if article_tags:
            candidate_texts = [t.get_text(separator=' ', strip=True) for t in article_tags]
            candidate_texts = sorted(candidate_texts, key=lambda s: len(s), reverse=True)
            text = candidate_texts[0] if candidate_texts else ''
        else:
            text = soup.get_text(separator=' ', strip=True)
        text = re.sub(r'\s+', ' ', text).strip()
        title_tag = soup.find('title')
        title_text = title_tag.get_text(strip=True) if title_tag else ''
        combined = (title_text + ' ' + text).strip() if title_text else text
        if len(combined) < 50:
            raise HTTPException(status_code=400, detail="Failed to extract meaningful article text from URL.")
        return combined
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to extract text: {e}")

def get_top_words(attention_weights: np.ndarray, tokens: list, top_k: int = 5) -> str:
    attention_scores = attention_weights.mean(axis=0)
    top_indices = np.argsort(attention_scores)[-top_k:][::-1]
    top_tokens = [tokens[i] for i in top_indices if tokens[i] not in ['[CLS]', '[SEP]', '[PAD]']]
    top_tokens = [t.replace('##', '') for t in top_tokens]
    seen = set(); unique=[]
    for t in top_tokens:
        if t.lower() not in seen:
            seen.add(t.lower()); unique.append(t)
    return ", ".join(unique[:top_k])

def predict(text: str) -> dict:
    if not text or len(text.strip()) < 10:
        raise HTTPException(status_code=400, detail="Text too short.")
    encoding = tokenizer(text, add_special_tokens=True, max_length=512, padding='max_length', truncation=True, return_attention_mask=True, return_tensors='pt')
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_attentions=True)
    logits = outputs.logits
    probs = torch.softmax(logits, dim=1)
    confidence = float(torch.max(probs).item() * 100)
    prediction = int(torch.argmax(probs, dim=1).item())
    label = "Real" if prediction == 1 else "Fake"
    reason = "Reasoning not available."
    try:
        attentions = outputs.attentions[-1][0].cpu().numpy()
        tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
        top_words = get_top_words(attentions, tokens)
        reason = f"Key indicators: {top_words}"
    except Exception:
        pass
    return {"label": label, "confidence": round(confidence,2), "reason": reason}

@app.on_event("startup")
async def startup_event():
    load_model()

@app.get("/")
async def root():
    return {"status":"online", "message":"Fake News Detection API running"}

@app.get("/health")
async def health():
    return {"status":"healthy", "model_loaded": model is not None, "device": str(device)}

@app.post("/predict", response_model=PredictionResponse)
async def predict_news(req: PredictionRequest):
    if not req.text and not req.url:
        raise HTTPException(status_code=400, detail="Provide 'text' or 'url'.")
    text = req.text if req.text else extract_text_from_url(req.url)
    return predict(text)