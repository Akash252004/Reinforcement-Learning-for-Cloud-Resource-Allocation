# Cloud Resource Allocation - Dockerfile

FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY envs/ ./envs/
COPY agents/ ./agents/
COPY experiments/ ./experiments/
COPY evaluate.py .

# Create directories for outputs
RUN mkdir -p logs models plots notebooks

# Set environment variables
ENV PYTHONUNBUFFERED=1

# Default command (can be overridden)
CMD ["python", "-u", "agents/train_dqn.py"]
