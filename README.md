# Doctor AI Bot

An AI Medical Diagnostician and Pharmacist built with Python, LangGraph, and Gradio. 
It uses the Google Serper API to search for drug alternatives, and features a "Human-in-the-Loop" safeguard that requires the user to confirm they have a prescription before dispensing information about dangerous or scheduled medicines.

## Local Setup

1. Make sure you have `uv` installed (`pip install uv`).
2. Run `uv sync` to create the virtual environment and install all dependencies defined in `pyproject.toml`.
3. Create a `.env` file (you can copy `.env.example` to `.env`) and add your API keys:
   - `OPENAI_API_KEY`: Your OpenAI Key
   - `SERPER_API_KEY`: Your Google Serper API Key (from serper.dev)
4. Run the app using uv: `uv run app.py`

## Deploy to GCP Cloud Run

1. Build the Docker image:
   `docker build -t gcr.io/YOUR_PROJECT_ID/doctor-ai-bot .`
2. Push to Google Container Registry or Artifact Registry:
   `docker push gcr.io/YOUR_PROJECT_ID/doctor-ai-bot`
3. Deploy to Cloud Run:
   `gcloud run deploy doctor-ai-bot --image gcr.io/YOUR_PROJECT_ID/doctor-ai-bot --platform managed --allow-unauthenticated --set-secrets="OPENAI_API_KEY=openai-key:latest,SERPER_API_KEY=serper-key:latest"`
