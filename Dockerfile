# Use the official Python image.
FROM python:3.10-slim

# Install uv for fast dependency management
RUN pip install uv

# Allow statements and log messages to immediately appear in the Knative logs
ENV PYTHONUNBUFFERED=True

# Copy local code to the container image.
ENV APP_HOME=/app
WORKDIR $APP_HOME
COPY . ./

# Expose the port Gradio runs on
EXPOSE 8080

# Run the web service on container startup using uv run
CMD ["uv", "run", "app.py"]
