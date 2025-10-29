# --------------------------------------------------
# 1️⃣ Base image
# --------------------------------------------------
FROM python:3.11-slim

# --------------------------------------------------
# 2️⃣ Working directory
# --------------------------------------------------
WORKDIR /app

# --------------------------------------------------
# 3️⃣ Install system dependencies
# --------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# --------------------------------------------------
# 4️⃣ Install Python dependencies
# --------------------------------------------------
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# --------------------------------------------------
# 5️⃣ Copy your full project into container
# --------------------------------------------------
COPY . .

# --------------------------------------------------
# 6️⃣ Create folders (safe if already exist)
# --------------------------------------------------
RUN mkdir -p data/raw data/processed models

# --------------------------------------------------
# 8️⃣ Environment variables
# --------------------------------------------------
ENV PYTHONPATH=/app
ENV FLASK_APP=app/main.py
ENV FLASK_ENV=production

# --------------------------------------------------
# 9️⃣ Expose ports for Flask + Streamlit
# --------------------------------------------------
EXPOSE 5000 8501

# --------------------------------------------------
# 🔟 FIXED: Simple CMD for production (Flask only)
# --------------------------------------------------
CMD ["python", "app/main.py"]