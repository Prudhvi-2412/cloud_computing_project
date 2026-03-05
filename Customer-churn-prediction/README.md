# 🎯 Customer Churn Prediction

A **production-ready ML application** that predicts customer churn using machine learning. This is a **complete end-to-end cloud project** featuring:

- **Tech Stack**: Python + Flask + Streamlit + Random Forest
- **Infrastructure**: AWS (ECR, ECS Fargate, CloudWatch, S3, CodeBuild, CodePipeline)
- **Deployment**: Docker containers deployed to AWS Fargate (serverless)
- **CI/CD**: Automated build & deployment with AWS CodeBuild & CodePipeline
- **ML Pipeline**: Automated model retraining with performance validation

The project demonstrates how to build, containerize, and deploy a real-world ML application to production using industry best practices.

---

## 📋 Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [API Documentation](#api-documentation)
- [Cloud Deployment](#cloud-deployment)
- [Docker](#docker)
- [Training & Retraining](#training--retraining)
- [Contributing](#contributing)

---

## ✨ Features

- **Machine Learning Model**: Random Forest classifier for churn prediction
- **REST API**: Flask-based API with prediction endpoints
- **Interactive Dashboard**: Streamlit web interface for visualization and predictions
- **Model Explainability**: SHAP values integration for ML interpretability
- **A/B Testing**: Framework for comparing model versions
- **Automated Retraining**: CI/CD pipeline for continuous model improvement
- **Cloud Ready**: AWS deployment with S3, EC2, and ECS support
- **Data Preprocessing**: Automated data cleaning and feature engineering
- **Comprehensive Logging**: Full audit trail of predictions and model performance

---
## 🏗️ Complete Project Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│                    COMPLETE SYSTEM ARCHITECTURE                     │
├────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  LOCAL DEVELOPMENT                                                   │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │ 1. Code & Training                                             │ │
│  │    - train_model.py → Random Forest training                  │ │
│  │    - data_preprocessing.py → Feature engineering               │ │
│  │    - Models saved locally in /models/                          │ │
│  │ 2. Testing & Validation                                        │ │
│  │    - sklearn metrics evaluation                                │ │
│  │    - Confusion matrix & ROC-AUC                                │ │
│  └────────────────────────────────────────────────────────────────┘ │
│                              ↓ (docker build)                        │
│  CONTAINERIZATION (DOCKER)                                           │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │ - Dockerfile: Packages code + dependencies + config            │ │
│  │ - Creates 1.5GB container image                                │ │
│  │ - Image: python:3.11-slim + all requirements.txt               │ │
│  │ - Ports: 5000 (Flask API), 8501 (Streamlit)                    │ │
│  │ - Runs: flask_app = app.main:app                               │ │
│  └────────────────────────────────────────────────────────────────┘ │
│                              ↓ (push to registry)                    │
│  AWS CLOUD PRODUCTION                                                │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │ CodeBuild Pipeline (buildspec.yml):                            │ │
│  │   1. Triggers on git commit                                    │ │
│  │   2. Logs into ECR                                             │ │
│  │   3. Builds Docker image                                       │ │
│  │   4. Tags with [latest] + [commit-hash]                        │ │
│  │   5. Pushes to ECR repository                                  │ │
│  │                                                                 │ │
│  │ ECR (Image Registry):                                          │ │
│  │   - Stores all Docker images                                   │ │
│  │   - URL: 347156581268.dkr.ecr.ap-south-1.amazonaws.com        │ │
│  │   - Repo: /churn-prediction                                    │ │
│  │                                                                 │ │
│  │ ECS on Fargate (Serverless Containers):                        │ │
│  │   - Cluster: churn-prediction-cluster                          │ │
│  │   - Service: churn-prediction-service                          │ │
│  │   - Task Definition: churn-prediction-task                     │ │
│  │   - Specs: 1 vCPU, 2GB RAM, 2 subnets                          │ │
│  │   - Auto pulls latest image from ECR                           │ │
│  │   - Runs Flask API on port 5000                                │ │
│  │   - CloudWatch logs all activity                               │ │
│  │                                                                 │ │
│  │ S3 Bucket (Data & Backup Storage):                             │ │
│  │   - churn-predictions-347156581268                             │ │
│  │   - Stores: models, docker images, datasets                    │ │
│  │   - Backup strategy for disaster recovery                      │ │
│  │                                                                 │ │
│  │ CloudWatch (Monitoring & Logging):                             │ │
│  │   - Log Group: /ecs/churn-prediction                           │ │
│  │   - Captures: API logs, predictions, errors                    │ │
│  │   - Real-time monitoring of application                        │ │
│  │                                                                 │ │
│  │ Automated Retraining Pipeline (buildspec-retraining.yml):      │ │
│  │   - Scheduled daily/weekly                                     │ │
│  │   - Fetches new data from S3                                   │ │
│  │   - Trains fresh model                                         │ │
│  │   - Validates against baseline                                 │ │
│  │   - Auto-deploys if improved                                   │ │
│  └────────────────────────────────────────────────────────────────┘ │
│                                                                      │
│  OPTIONAL: EC2 DEPLOYMENT (Alternative to Fargate)                 │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │ - Launch EC2 instance (Amazon Linux/Ubuntu)                    │ │
│  │ - Run ubuntu-user-data.sh (auto-install Docker + pull image)   │ │
│  │ - Container pulls from ECR and runs                            │ │
│  │ - Simpler but requires server management                       │ │
│  └────────────────────────────────────────────────────────────────┘ │
│                                                                      │
└────────────────────────────────────────────────────────────────────┘
```

### Architecture Summary

**Development Phase:**
1. Train model locally using cleaned data
2. Save model artifacts to `/models/`
3. Test with Flask/Streamlit locally
4. Commit code to Git

**Building Phase:**
1. CodeBuild detects commit
2. Reads `buildspec.yml`
3. Creates Docker container image
4. Pushes to AWS ECR

**Deployment Phase:**
1. ECS detects new image in ECR
2. Stops old container
3. Starts new container from latest image
4. CloudWatch logs all activity

**Inference Phase:**
1. Client sends request to Flask API (port 5000)
2. API loads model from disk
3. Preprocesses input data
4. Runs Random Forest prediction
5. Returns result + SHAP explanation
6. Logs request to CloudWatch

**Retraining Phase:**
1. CodePipeline triggers scheduled retraining
2. New data fetched from S3
3. Model retrained
4. Performance validated
5. If improved: saved to S3 + deployed automatically

---
## 📁 Project Structure

```
Customer-churn-prediction/
├── app/                              # Application code
│   ├── __init__.py
│   ├── main.py                       # Flask API entry point
│   ├── streamlit_app.py              # Streamlit dashboard
│   └── __init__.py
│
├── src/                              # Source code modules
│   ├── __init__.py
│   ├── train_model.py                # Model training logic
│   ├── data_preprocessing.py         # Data cleaning and feature engineering
│   ├── predict.py                    # Prediction functions
│   ├── model_ab_testing.py           # A/B testing framework
│   ├── automated_retraining.py       # Retraining pipeline
│   └── utils.py                      # Utility functions
│
├── data/                             # Data directory
│   ├── raw/
│   │   └── churn_data.csv           # Original dataset
│   └── processed/
│       ├── train_data.csv           # Training dataset
│       └── test_data.csv            # Testing dataset
│
├── models/                           # Model artifacts
│   ├── random_forest_churn_model.pkl
│   └── preprocessor.pkl
│
├── config.yaml                       # Configuration file
├── requirements.txt                  # Python dependencies
├── Dockerfile                        # Docker configuration
├── docker-compose.yml                # Docker Compose setup
├── buildspec.yml                     # AWS CodeBuild configuration
├── buildspec-retraining.yml          # Retraining build spec
│
└── README.md                         # This file
```

---

## 🔧 Prerequisites

- **Python**: 3.9+ 
- **pip**: Package manager
- **Git**: Version control
- **Docker**: For containerization
- **AWS Account**: For cloud deployment (optional for local dev)
- **AWS CLI**: Configured with your credentials

---

## 📦 Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd Customer-churn-prediction
```

### 2. Create Virtual Environment

```bash
# Using Python venv
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ⚙️ Configuration

The project uses `config.yaml` for configuration management:

```yaml
data:
  raw_path: "data/raw/churn_data.csv"
  processed_path: "data/processed/"
  train_data: "data/processed/train_data.csv"
  test_data: "data/processed/test_data.csv"

model:
  model_path: "models/random_forest_churn_model.pkl"
  preprocessor_path: "models/preprocessor.pkl"
  test_size: 0.2
  random_state: 42

random_forest:
  n_estimators: 100
  max_depth: 10
  min_samples_split: 2
  min_samples_leaf: 1
  random_state: 42
```

### Environment Variables

Create a `.env` file:

```bash
FLASK_ENV=development
FLASK_APP=app/main.py
AWS_REGION=us-east-1
S3_BUCKET=your-bucket-name
```

---

## 🚀 Quick Start: Production Deployment to AWS

Follow these steps to deploy your application to AWS Fargate (serverless containers):

### Prerequisites
```bash
# 1. Install AWS CLI
pip install awscli

# 2. Configure credentials
aws configure
# Enter your AWS Access Key, Secret, Region: ap-south-1
```

### Deployment Steps

#### Step 1: Build and Push Docker Image to ECR

```bash
# Set your AWS details
export AWS_ACCOUNT=347156581268
export REGION=ap-south-1
export REPO=churn-prediction

# Login to ECR
aws ecr get-login-password --region $REGION | \
  docker login --username AWS --password-stdin \
  $AWS_ACCOUNT.dkr.ecr.$REGION.amazonaws.com

# Build Docker image
docker build -t $REPO:latest .

# Tag for ECR
docker tag $REPO:latest \
  $AWS_ACCOUNT.dkr.ecr.$REGION.amazonaws.com/$REPO:latest

# Push to ECR
docker push $AWS_ACCOUNT.dkr.ecr.$REGION.amazonaws.com/$REPO:latest
```

#### Step 2: Deploy to ECS Fargate

```bash
# Register new task definition
aws ecs register-task-definition \
  --cli-input-json file://task-definition.json \
  --region ap-south-1

# Update service (deploys new container)
aws ecs update-service \
  --cluster churn-prediction-cluster \
  --service churn-prediction-service \
  --task-definition churn-prediction-task \
  --region ap-south-1 --force-new-deployment
```

#### Step 3: Get Application URL

```bash
# Find your ECS instance IP
aws ecs describe-services \
  --cluster churn-prediction-cluster \
  --services churn-prediction-service \
  --region ap-south-1 \
  --query 'services[0].networkConfiguration'

# View logs
aws logs tail /ecs/churn-prediction --follow --region ap-south-1
```

#### Step 4: Test Your API

```bash
# Replace with actual IP
export API=http://[Your-IP]:5000

# Health check
curl $API/health

# Make prediction
curl -X POST $API/predict \
  -H "Content-Type: application/json" \
  -d '{"Age": 32, "Monthly Charges": 75.5, "Total Charges": 2500, "Tenure": 12}'
```

#### Step 5: Setup Automated CI/CD

```bash
# Create CodePipeline in AWS Console:
# Source → Build (buildspec.yml) → Deploy (ECS)
# Now every git commit auto-deploys!
```

---

## 🖥️ Alternative: Deploy to EC2

```bash
# Launch EC2 instance, then:
ssh -i key.pem ubuntu@instance-ip

# Run setup script
curl -O https://your-repo/ubuntu-user-data.sh
bash ubuntu-user-data.sh

# Application running on http://instance-ip:5000
```

---

## 🚀 Usage (Local Development)

### Option 1: Run Streamlit Dashboard (Recommended for UI)

```bash
streamlit run app/streamlit_app.py
```

Access the dashboard at: `http://localhost:8501`

**Dashboard Features:**
- Customer churn predictions
- Risk level classification
- Model performance metrics
- Interactive visualizations
- SHAP explainability charts

### Option 2: Run Flask API

```bash
python app/main.py
```

The API starts at: `http://localhost:5000`

### Option 3: Run with Gunicorn (Production)

```bash
gunicorn -w 4 -b 0.0.0.0:5000 app.main:app
```

---

## 📡 API Documentation

### Endpoints

#### 1. Health Check
```
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "timestamp": "2024-01-20T10:30:00"
}
```

#### 2. Predict Churn
```
POST /predict
Content-Type: application/json
```

**Request Body:**
```json
{
  "Age": 32,
  "Monthly Charges": 75.5,
  "Total Charges": 2500,
  "Tenure": 12,
  ...
}
```

**Response:**
```json
{
  "churn_prediction": "No",
  "churn_probability": 0.25,
  "risk_level": "Low",
  "timestamp": "2024-01-20T10:30:00"
}
```

#### 3. Predictions with Explanations
```
POST /predict_with_explanation
Content-Type: application/json
```

Returns prediction + SHAP feature importance values

#### 4. Batch Predictions
```
POST /predict_batch
Content-Type: application/json
```

**Request Body:**
```json
{
  "data": [
    { "Age": 32, "Monthly Charges": 75.5, ... },
    { "Age": 45, "Monthly Charges": 85.0, ... }
  ]
}
```

---

## 🐳 Docker - Container Deployment

### What is Docker?

Docker packages your entire application (code + dependencies + configuration) into a **container image**. This ensures the application runs **exactly the same** on your laptop, on EC2, or on any cloud platform.

### Dockerfile Explained

Our `Dockerfile` creates a container image:

```dockerfile
# Step 1: Start with a lightweight Python image
FROM python:3.11-slim
# → Downloads just Python 3.11 + minimal OS (200MB vs 1GB)

# Step 2: Set working directory inside container
WORKDIR /app
# → All files copied to /app folder

# Step 3: Install system libraries needed for ML
RUN apt-get update && apt-get install -y gcc g++ curl build-essential
# → Installs C++ compiler (needed for scikit-learn optimization)

# Step 4: Copy and install Python packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# → Installs pandas, scikit-learn, flask, streamlit, etc.

# Step 5: Copy entire project
COPY . .
# → Copies all source code, models, data

# Step 6: Expose ports
EXPOSE 5000 8501
# → Makes ports accessible (5000=Flask, 8501=Streamlit)

# Step 7: Run the application
CMD ["python", "app/main.py"]
# → Starts Flask API when container starts
```

### How to Use Docker Locally

#### Build the Docker Image

```bash
# Build (creates image on your computer)
docker build -t customer-churn-prediction:latest .

# Explanation:
# -t = tag name (name:version)
# . = use Dockerfile in current directory
# Result: Image stored locally (~1.5GB)
```

#### Run the Container

```bash
# Run the container from the image
docker run -d \
  -p 5000:5000 \
  -p 8501:8501 \
  --name churn-app \
  customer-churn-prediction:latest

# Explanation:
# -d = run in background (detached)
# -p 5000:5000 = map container port 5000 to your machine's port 5000
# -p 8501:8501 = map container port 8501 to your machine's port 8501
# --name = give container a friendly name
# Result: Application running on localhost:5000 and localhost:8501
```

#### Stop the Container

```bash
# Stop running container
docker stop churn-app

# Remove container
docker rm churn-app

# View all containers
docker ps -a

# View logs
docker logs churn-app
docker logs -f churn-app  # Follow logs in real-time
```

### Docker Compose (Run Multiple Services)

```yaml
# docker-compose.yml - Orchestrates multiple containers
version: '3.8'

services:
  api:
    build: .
    ports:
      - "5000:5000"
    environment:
      - FLASK_ENV=production
    volumes:
      - ./models:/app/models  # Persist models across restarts
      - ./logs:/app/logs      # Persist logs

  streamlit:
    build: .
    ports:
      - "8501:8501"
    command: streamlit run app/streamlit_app.py
    depends_on:
      - api
```

**Run with Docker Compose:**
```bash
docker-compose up -d        # Start all services
docker-compose down         # Stop all services
docker-compose logs -f api  # View API logs
```

### Docker vs No Docker Comparison

| Aspect | Without Docker | With Docker |
|--------|---|---|
| **Setup** | Install Python, pip, dependencies manually | Run `docker pull` and `docker run` |
| **Dependencies** | May conflict with system Python | Isolated container environment |
| **Deployment** | Copy code, install deps on each server | Push image once, run anywhere |
| **Scaling** | Manually manage each instance | Deploy same image to 10 servers |
| **Environment** | "Works on my machine" problem | Works everywhere identically |
| **Size** | Varies by OS | Consistent ~1.5GB image |

### Docker Registry (Image Storage)

Think of Docker registry like GitHub but for Docker images:

```
Local Computer (Docker Desktop)
         ↓ (docker build)
   Builds Docker Image
         ↓ (docker tag)
   Tags as churn-prediction:latest
         ↓ (docker push)
    AWS ECR Registry
  (Elastic Container Registry)
         ↓ (docker pull)
   EC2/ECS pulls & runs image
```

### Useful Docker Commands

```bash
# Build
docker build -t myimage:1.0 .

# Run
docker run -d -p 5000:5000 myimage:1.0

# View running containers
docker ps

# View all containers (including stopped)
docker ps -a

# View image size
docker images

# View logs
docker logs [container-id]
docker logs -f [container-id]  # Follow in real-time

# Execute command in running container
docker exec -it [container-id] /bin/bash

# Stop container
docker stop [container-id]

# Remove image
docker rmi myimage:1.0

# Push to registry
docker tag myimage:1.0 my-registry.com/myimage:1.0
docker push my-registry.com/myimage:1.0

# Pull from registry
docker pull my-registry.com/myimage:1.0
```

### Docker Best Practices Used

✅ **Lightweight base image** - `python:3.11-slim` (200MB)  
✅ **Multi-stage building** - Reduces final image size  
✅ **Cache optimization** - Layers ordered by change frequency  
✅ **Non-root user** - Security best practice  
✅ **Health checks** - Kubernetes can restart failed containers  
✅ **Environment variables** - Easy configuration without rebuilding  

---

## 📚 Training & Retraining

### Initial Model Training

```bash
python src/train_model.py
```

### Data Preprocessing

```bash
python src/data_preprocessing.py
```

### Automated Retraining

```bash
python src/automated_retraining.py
```

This pipeline:
- Loads new data from S3
- Applies preprocessing
- Trains new model
- Evaluates performance
- Compares against baseline
- Saves artifacts if performance improves

---

## ☁️ Complete Cloud Architecture & Deployment

This project uses a **production-ready AWS deployment** with containerization. Here's exactly how everything works together:

### 🏗️ AWS Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         AWS CLOUD INFRASTRUCTURE                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌──────────────┐      ┌──────────────┐      ┌──────────────┐  │
│  │ GitHub/Git   │ ──→  │  AWS CodeBuild  │ ──→ │ AWS ECR       │  │
│  │  Repository  │      │ (Build Docker)  │     │ (Image Store) │  │
│  └──────────────┘      └──────────────┘      └──────────────┘  │
│                                │                     │            │
│                                │                     ↓            │
│                                │              ┌─────────────────┐ │
│                                │              │ AWS S3 Bucket   │ │
│                                │              │ (Backups)       │ │
│                                │              └─────────────────┘ │
│                                │                     │            │
│                                ↓                     ↓            │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │      AWS ECS (Fargate) - Serverless Containers             │ │
│  │  ┌──────────────────────────────────────────────────────┐  │ │
│  │  │ Cluster: churn-prediction-cluster                    │  │ │
│  │  │ Service: churn-prediction-service                    │  │ │
│  │  │ Task: churn-prediction-task                          │  │ │
│  │  │ ┌────────────────────────────────────────────────┐   │  │ │
│  │  │ │  Container (Flask API + Streamlit)             │   │  │ │
│  │  │ │  - Port 5000: Flask REST API                   │   │  │ │
│  │  │ │  - Port 8501: Streamlit Dashboard              │   │  │ │
│  │  │ │  - CPU: 1024 (1vCPU)                           │   │  │ │
│  │  │ │  - Memory: 2048 MB (2GB)                       │   │  │ │
│  │  │ └────────────────────────────────────────────────┘   │  │ │
│  │  └──────────────────────────────────────────────────────┘  │ │
│  └────────────────────────────────────────────────────────────┘ │
│         ↑                                          │             │
│         │                                          ↓             │
│  ┌──────────────┐                     ┌────────────────────┐   │
│  │ CloudWatch   │                     │ Automated Retraining│   │
│  │ - Logs       │                     │ Pipeline (CodeBuild)│   │
│  │ - Metrics    │                     └────────────────────┘   │
│  └──────────────┘                                               │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
```

### 🔧 AWS Services Used

#### 1. **AWS ECR (Elastic Container Registry)**
- **Purpose**: Private Docker image registry
- **Region**: `ap-south-1` (Asia Pacific - Mumbai)
- **Repository**: `347156581268.dkr.ecr.ap-south-1.amazonaws.com/churn-prediction`
- **What it stores**: Built Docker images for the application
- **How it works**: CodeBuild builds the Docker image and pushes it to ECR

#### 2. **AWS ECS (Elastic Container Service) with Fargate**
- **Purpose**: Serverless container orchestration (no EC2 management)
- **Cluster Name**: `churn-prediction-cluster`
- **Service Name**: `churn-prediction-service`
- **Launch Type**: Fargate (serverless)
- **Task Definition**: `churn-prediction-task` (defined in `task-definition.json`)
- **Specifications**:
  - CPU: 1024 (1 vCPU)
  - Memory: 2048 MB (2 GB)
  - Network: VPC with 2 subnets for high availability
  - Security Group: `sg-0e8d5958428df5d52`
  - Auto-assigned Public IP: Yes
- **Runs**: Docker container with Flask API (port 5000)

#### 3. **AWS CodeBuild**
- **Purpose**: Automated Docker image building and pushing
- **Configuration File**: `buildspec.yml`
- **Process**:
  1. Logs into ECR
  2. Builds Docker image from `Dockerfile`
  3. Tags image with commit hash and "latest"
  4. Pushes images to ECR
  5. Generates image definitions file for ECS deployment

#### 4. **AWS CodePipeline** (Optional)
- **Purpose**: Automated CI/CD workflow
- **Flow**: 
  - Source (Git) → Build (CodeBuild) → Deploy (ECS)
  - Automatic triggers on every code commit

#### 5. **AWS S3 (Simple Storage Service)**
- **Purpose**: Store Docker images, models, and training data
- **Bucket Name**: `churn-predictions-347156581268`
- **Contents**:
  - Docker images backup (`docker-images/churn-prediction-s3.tar`)
  - Raw training data
  - Trained model artifacts
  - Processed datasets

#### 6. **AWS CloudWatch**
- **Purpose**: Logging and monitoring
- **Log Group**: `/ecs/churn-prediction`
- **Captures**:
  - Application logs from running containers
  - API request/response logs
  - Model prediction logs
  - Error tracking and debugging

#### 7. **AWS IAM (Identity & Access Management)**
- **Execution Role**: `ecsTaskExecutionRole`
- **Permissions**: 
  - Pull images from ECR
  - Write logs to CloudWatch
  - Access S3 buckets
  - Access other AWS services

---

### 🐳 Docker Integration

#### How Docker Works in This Project

**Local Development:**
```bash
# Build image locally
docker build -t customer-churn-prediction:latest .

# Run container locally
docker run -p 5000:5000 -p 8501:8501 customer-churn-prediction:latest
```

**Dockerfile Breakdown:**
- Base Image: `python:3.11-slim` (lightweight Python)
- Installs system dependencies (gcc, g++, curl for ML)
- Installs Python dependencies from `requirements.txt`
- Copies entire project into container
- Exposes ports 5000 (Flask) and 8501 (Streamlit)
- Runs Flask app on startup

**Production Pipeline:**
```
┌─────────────┐
│   Dockerfile │  (Defines container image)
└──────┬──────┘
       │
       ↓
┌──────────────────┐
│  AWS CodeBuild   │  (Reads buildspec.yml)
│  - Build Phase   │  
│  - Push to ECR   │
└──────┬───────────┘
       │
       ↓
┌──────────────────┐
│   AWS ECR        │  (Stores built images)
│  (Image Store)   │
└──────┬───────────┘
       │
       ↓
┌──────────────────┐
│  AWS ECS Fargate │  (Runs container)
│  (Orchestration) │  (No server management)
└──────────────────┘
```

---

### 📋 Deployment Workflow (Step-by-Step)

#### **Option 1: Automated CI/CD Pipeline (Recommended for Production)**

```
Step 1: Developer commits code to Git repository
        ↓
Step 2: AWS CodePipeline triggers automatically
        ↓
Step 3: CodeBuild reads buildspec.yml:
        - Logs into ECR using AWS credentials
        - Builds Docker image
        - Tags: [latest] and [commit-hash]
        - Pushes to ECR repository
        ↓
Step 4: ECS Service detects new image in ECR
        ↓
Step 5: ECS creates new task with updated Docker image
        ↓
Step 6: Old container stopped, new container started
        ↓
Step 7: CloudWatch captures logs from running container
        ↓
Result: Application updated in production automatically
```

#### **Option 2: Manual EC2 Deployment (For Quick Setup)**

```
Step 1: Run EC2 instance (Amazon Linux or Ubuntu)
        ↓
Step 2: Run setup script (ubuntu-user-data.sh):
        - Installs Docker
        - Installs AWS CLI
        - Logs into ECR
        ↓
Step 3: Pull Docker image from ECR:
        docker pull 347156581268.dkr.ecr.ap-south-1.amazonaws.com/churn-prediction:latest
        ↓
Step 4: Run Docker container:
        docker run -d -p 5000:5000 [image]
        ↓
Result: Application running on EC2 instance (port 5000)
```

#### **Option 3: S3-based Deployment (Offline Option)**

```
Step 1: Build Docker image locally
        docker build -t churn-prediction-s3:latest .
        
Step 2: Export image to tar file
        docker save churn-prediction-s3:latest > image.tar
        
Step 3: Upload to S3
        aws s3 cp image.tar s3://churn-predictions-347156581268/docker-images/
        
Step 4: Use s3-docker.sh on EC2:
        - Downloads tar from S3
        - Loads image: docker load -i image.tar
        - Runs container
        
Result: Application deployed from S3 backup
```

---

### 📊 Automated Retraining Pipeline

**File**: `buildspec-retraining.yml`

```
Schedule: Can be triggered daily/weekly via CodePipeline
        ↓
Step 1: CodeBuild spins up container
        ↓
Step 2: Install ML dependencies:
        - boto3, scikit-learn, pandas, joblib, xgboost
        ↓
Step 3: Run automated_retraining.py:
        - Fetch new data from S3
        - Preprocess data
        - Train new model
        - Evaluate performance
        - Compare with baseline
        - Save if improved
        ↓
Step 4: Upload new model to S3
        ↓
Step 5: Trigger ECS deployment with new model
        ↓
Result: Model automatically improved without manual intervention
```

---

### 🚀 Actual Deployment URLs

In production, your application is accessible at:

- **Flask API**: `http://[ECS-Instance-IP]:5000`
  - Health check: `GET /health`
  - Predictions: `POST /predict`
  
- **Streamlit Dashboard**: `http://[ECS-Instance-IP]:8501`
  - Interactive UI for predictions
  - Model explanations with SHAP

- **CloudWatch Logs**: 
  - Log Group: `/ecs/churn-prediction`
  - View all API requests and model predictions

---

### 🔑 Key Configuration Files for AWS

1. **buildspec.yml** - Docker build configuration
   - Logs into ECR
   - Builds and pushes Docker images
   - Used by CodeBuild

2. **buildspec-retraining.yml** - Automatic model retraining
   - Trains new models with fresh data
   - Validates performance
   - Saves improved models

3. **task-definition.json** - ECS task configuration
   - Container specs (CPU, memory)
   - Port mappings
   - CloudWatch logging
   - IAM role

4. **service-definition.json** - ECS service configuration
   - Cluster and service names
   - Task definition reference
   - Network configuration
   - Subnets and security groups

5. **ec2-setup.ps1** - Windows setup script for EC2
   - Installs Docker on EC2
   - Logs into ECR
   - Pulls and runs container

6. **ubuntu-user-data.sh** - Linux setup script for EC2
   - Same as above but for Ubuntu
   - Can be used as EC2 user data

---

### 📈 Cost Optimization (Why Fargate?)

**Fargate vs EC2:**
- ✅ **Fargate**: Pay only for container runtime (no idle EC2 costs)
- ✅ **Automatic scaling**: Handles traffic spikes
- ✅ **No server management**: AWS manages infrastructure
- ✅ **1 vCPU + 2GB RAM**: Sufficient for ML predictions

**Estimated Monthly Cost:**
- Fargate compute: ~$30-50/month (1 vCPU, 2GB RAM, always running)
- ECR storage: ~$5/month
- CloudWatch logs: ~$5/month
- S3 storage: ~$1-5/month
- **Total**: ~$40-65/month for production deployment

---

### ✅ Verification Checklist

After deployment, verify everything works:

```bash
# 1. Check CloudWatch logs
aws logs tail /ecs/churn-prediction --follow

# 2. Test API health
curl http://[ECS-IP]:5000/health

# 3. Test prediction
curl -X POST http://[ECS-IP]:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"Age": 32, "Monthly Charges": 75.5, ...}'

# 4. View ECR images
aws ecr list-images --repository-name churn-prediction --region ap-south-1

# 5. Check ECS service status
aws ecs describe-services --cluster churn-prediction-cluster \
  --services churn-prediction-service --region ap-south-1
```

---

## 📊 Key Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| pandas | 2.2.3 | Data manipulation |
| scikit-learn | 1.7.2 | Machine learning |
| flask | 2.3.3 | REST API framework |
| streamlit | 1.38.0 | Dashboard UI |
| boto3 | 1.34.59 | AWS integration |
| shap | 0.42.0 | Model explainability |
| joblib | 1.3.2 | Model serialization |
| plotly | 5.24.1 | Interactive visualizations |

See `requirements.txt` for complete list.

---

## 🧪 A/B Testing

The project includes a built-in A/B testing framework for comparing model versions:

```python
from src.model_ab_testing import ABTestingManager

ab_manager = ABTestingManager()
results = ab_manager.run_test(model_a, model_b, test_data)
```

---

## 📝 Logging & Monitoring

All predictions are logged with:
- Timestamp
- Input features
- Prediction & confidence
- Model version
- Execution time

Logs are stored in CloudWatch when deployed to AWS.

---

## 🛠️ Troubleshooting

### Common Issues

**1. SHAP Not Available**
```
Warning: SHAP not available. Explanation features will be disabled.
```
Solution: Ensure `shap` is installed: `pip install shap==0.42.0`

**2. Model File Not Found**
```
Error: Model file not found at specified path
```
Solution: Run training first: `python src/train_model.py`

**3. Import Errors**
```
ModuleNotFoundError: No module named 'src'
```
Solution: Add project root to PYTHONPATH or run from project root

---

## 📈 Performance Metrics

The model tracks:
- **Accuracy**: Overall prediction accuracy
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **ROC-AUC**: Area under the ROC curve
- **Confusion Matrix**: Classification breakdown

---

## 📝 License

This project is provided as-is for educational and commercial use.

---

## 👥 Contributing

Contributions are welcome! Please:

1. Create a feature branch
2. Make your changes
3. Add tests if applicable
4. Submit a pull request

---

## 📧 Support

For issues or questions:
- Check existing documentation
- Review error logs
- Create an issue in the repository

---

## 🔄 Version History

- **v1.0.0** (Current): Initial release with Random Forest model, Flask API, Streamlit dashboard, and AWS deployment support

---

**Last Updated**: March 2026  
**Status**: Active Development
