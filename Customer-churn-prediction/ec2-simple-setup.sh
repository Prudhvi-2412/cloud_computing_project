#!/bin/bash
echo "=== Starting Simple EC2 Setup ==="

# Update system
apt-get update -y

# Install Docker
apt-get install -y docker.io

# Start Docker service
systemctl start docker
systemctl enable docker

# Add ubuntu user to docker group
usermod -a -G docker ubuntu

# Install AWS CLI (required for ECR login)
apt-get install -y awscli

# Wait for Docker to be ready
echo "Waiting for Docker to start..."
sleep 30

# Login to ECR
echo "Logging into ECR..."
aws ecr get-login-password --region ap-south-1 | docker login --username AWS --password-stdin 347156581268.dkr.ecr.ap-south-1.amazonaws.com

# Pull the Docker image
echo "Pulling Docker image..."
docker pull 347156581268.dkr.ecr.ap-south-1.amazonaws.com/churn-prediction:latest

# Run the container
echo "Starting API container..."
docker run -d -p 5000:5000 347156581268.dkr.ecr.ap-south-1.amazonaws.com/churn-prediction:latest

echo "=== Setup Completed ==="
echo "API should be running on port 5000"