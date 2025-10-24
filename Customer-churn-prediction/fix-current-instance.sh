#!/bin/bash
# Fix current instance - Install SSM Agent and Docker

# Install SSM Agent (so we can connect)
cd /tmp
wget https://s3.ap-south-1.amazonaws.com/amazon-ssm-ap-south-1/latest/linux_amd64/amazon-ssm-agent.rpm
sudo yum install -y amazon-ssm-agent.rpm
sudo systemctl start amazon-ssm-agent
sudo systemctl enable amazon-ssm-agent

# Install Docker
sudo yum update -y
sudo amazon-linux-extras install docker -y
sudo service docker start
sudo usermod -a -G docker ec2-user

# Start your container
sudo docker run -d -p 5000:5000 --name churn-app 347156581268.dkr.ecr.ap-south-1.amazonaws.com/churn-prediction:latest

echo "SSM Agent and Docker installed at: 10/21/2025 19:42:44" > /home/ec2-user/fix-complete.txt
