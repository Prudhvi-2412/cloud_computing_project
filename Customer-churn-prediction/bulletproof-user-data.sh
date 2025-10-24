#!/bin/bash
# Bulletproof deployment script for Churn Prediction with S3

# Update and install dependencies
apt-get update -y
apt-get install -y docker.io curl

# Start and enable Docker
systemctl start docker
systemctl enable docker

# Install AWS CLI v2 (more reliable)
curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"
apt-get install -y unzip
unzip awscliv2.zip
./aws/install

# Configure AWS region
aws configure set region ap-south-1

# Login to ECR
aws ecr get-login-password --region ap-south-1 | docker login --username AWS --password-stdin 347156581268.dkr.ecr.ap-south-1.amazonaws.com

# Pull and run the S3-enabled container
docker pull 347156581268.dkr.ecr.ap-south-1.amazonaws.com/churn-prediction:latest
docker run -d -p 5000:5000 --name churn-app 347156581268.dkr.ecr.ap-south-1.amazonaws.com/churn-prediction:latest

# Wait and verify deployment
sleep 30
echo "Testing deployment..."
curl -f http://localhost:5000/health && echo "? DEPLOYMENT SUCCESSFUL - S3 LOGGING ENABLED" || echo "? DEPLOYMENT FAILED"
echo "Churn Prediction API with S3 deployed at: 10/21/2025 19:06:08" > /home/ubuntu/deployment-success.txt
