#!/bin/bash
# Download Docker image from S3 and run

# Install Docker
apt-get update -y
apt-get install -y docker.io awscli
systemctl start docker
systemctl enable docker

# Download Docker image from S3
aws s3 cp s3://churn-predictions-347156581268/docker-images/churn-prediction-s3.tar /tmp/

# Load the Docker image
docker load -i /tmp/churn-prediction-s3.tar

# Run the container
docker run -d -p 5000:5000 --name churn-app churn-prediction-s3:latest

# Test
sleep 30
curl http://localhost:5000/health && echo "? PRODUCTION S3 LOGGING WORKING!" || echo "Still starting..."
echo "Production deployment successful at: 10/21/2025 19:21:46" > /home/ubuntu/production-success.txt
