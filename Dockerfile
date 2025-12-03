FROM python:3.10-slim

# Install system dependencies + ffmpeg
RUN apt-get update && apt-get install -y ffmpeg wget sudo && rm -rf /var/lib/apt/lists/*

# Set the working directory
WORKDIR /app

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire project
COPY . .

# Make assets directory if not exists
RUN mkdir -p /app/assets

# Expose port for OAuth (YouTube upload)
EXPOSE 9000

CMD ["bash"]
