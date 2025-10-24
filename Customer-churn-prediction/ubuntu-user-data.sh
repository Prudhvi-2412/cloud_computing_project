#!/bin/bash
echo "🚀 Starting Ubuntu setup..."

# Update and install Docker (Ubuntu version)
apt update -y
apt install -y docker.io awscli

# Start Docker
systemctl start docker
systemctl enable docker
usermod -a -G docker ubuntu

# Wait for Docker to be ready
sleep 30

# Login to ECR
aws ecr get-login-password --region ap-south-1 | docker login --username AWS --password-stdin 347156581268.dkr.ecr.ap-south-1.amazonaws.com

# Pull and run container
docker pull 347156581268.dkr.ecr.ap-south-1.amazonaws.com/churn-prediction:latest
docker run -d -p 5000:5000 347156581268.dkr.ecr.ap-south-1.amazonaws.com/churn-prediction:latest

echo "✅ API should be running on port 5000"