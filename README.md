# 🛒 Rossmann Store Sales Prediction

A production-ready ML system for predicting daily sales of Rossmann stores using **FastAPI** + **Streamlit** with **Docker** support.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-green)
![Docker](https://img.shields.io/badge/Docker-Ready-blue)

## 🚀 Quick Start (Docker Hub)

**Anyone can run with a single command:**

```bash
docker-compose up -d
```

**Access:**
- 🌐 **Streamlit UI:** http://localhost:8501
- 📡 **API Docs:** http://localhost:8000/docs
- ❤️ **Health Check:** http://localhost:8000/health

**Stop:**
```bash
docker-compose down
```

---

## 🐳 Docker Hub Images

```bash
# Pull images
docker pull ajayrao43/rossmann-api:latest
docker pull ajayrao43/rossmann-streamlit:latest

# Run API
docker run -d -p 8000:8000 --name rossmann-api ajayrao43/rossmann-api:latest

# Run Streamlit (after API is running)
docker run -d -p 8501:8501 --link rossmann-api:api -e API_URL=http://api:8000/predict --name rossmann-streamlit ajayrao43/rossmann-streamlit:latest
```

---

## 💻 Local Development (Without Docker)

```bash
# Install dependencies
pip install -r requirements.txt

# Terminal 1: Start API
uvicorn app:app --host 0.0.0.0 --port 8000

# Terminal 2: Start Streamlit
streamlit run app1.py
```

---

## 📡 API Usage

### Health Check
```bash
curl http://localhost:8000/health
```

### Predict Sales
```bash
curl -X POST "http://localhost:8000/predict?model_type=xgb" \
  -H "Content-Type: application/json" \
  -d '{
    "Store": 1,
    "Date": "2015-07-31",
    "CompetitionDistance": 1270,
    "CompetitionOpenSinceMonth": 9,
    "CompetitionOpenSinceYear": 2008,
    "Promo": 1,
    "Promo2": 1,
    "Promo2SinceWeek": 13,
    "Promo2SinceYear": 2010,
    "StateHoliday": "0",
    "SchoolHoliday": 1,
    "StoreType": "a",
    "Assortment": "a"
  }'
```

---

## 📁 Project Structure

```
├── app.py              # FastAPI backend
├── app1.py             # Streamlit frontend
├── docker-compose.yml  # One-command deployment
├── Dockerfile.api      # API container
├── Dockerfile.streamlit # UI container
├── requirements.txt    # Dependencies
├── decision_tree.pkl   # Trained DT model
└── xgboost.json        # Trained XGB model
```

---

## 📝 License

MIT License
