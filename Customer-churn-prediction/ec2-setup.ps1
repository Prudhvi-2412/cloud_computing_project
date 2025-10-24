@"
#!/bin/bash
echo "🚀 Starting EC2 setup..."

# Update system and install Docker
yum update -y
amazon-linux-extras install docker -y
service docker start
usermod -a -G docker ec2-user

# Install AWS CLI
yum install awscli -y

# Wait for Docker to be ready
echo "Waiting for Docker to start..."
while ! docker info > /dev/null 2>&1; do
  sleep 5
done

echo "Docker is running. Logging into ECR..."

# Login to ECR
aws ecr get-login-password --region ap-south-1 | docker login --username AWS --password-stdin 347156581268.dkr.ecr.ap-south-1.amazonaws.com

echo "Pulling Docker image..."
# Pull the container
docker pull 347156581268.dkr.ecr.ap-south-1.amazonaws.com/churn-prediction:latest

echo "Starting API container..."
# Run the container
docker run -d -p 5000:5000 347156581268.dkr.ecr.ap-south-1.amazonaws.com/churn-prediction:latest

echo "✅ Setup completed! API should be running on port 5000"

# Keep the script running to see logs
docker logs -f `docker ps -q`
"@ | Out-File -FilePath "ec2-setup.sh" -Encoding ASCII