# 🎯 Sentiment Analyzer

Bu proje, kullanıcı yorumlarını pozitif veya negatif olarak sınıflandıran bir web tabanlı sistemdir.  
Backend kısmı **FastAPI**, frontend kısmı **React (Vite)** ile geliştirilmiştir.

---

## 🚀 Kurulum

### 🔹 Backend
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_tfidf.py
uvicorn app:app --reload --host 0.0.0.0 --port 8000
