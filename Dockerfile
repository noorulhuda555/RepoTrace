# RepoTrace Analyze API — use Dockerfile on Railway (skip Railpack)
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8080

WORKDIR /app

RUN apt-get update \
 && apt-get install -y --no-install-recommends git build-essential \
 && rm -rf /var/lib/apt/lists/*

COPY services/analyze_api/requirements-cloud.txt /app/requirements-cloud.txt

# CPU torch first (smaller / more reliable on free hosts), then API + ML deps
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r /app/requirements-cloud.txt

COPY AI_Orchestrator /app/AI_Orchestrator
COPY AI_Recommendation /app/AI_Recommendation
COPY AI_issue_understanding /app/AI_issue_understanding
COPY CodeIntelligence /app/CodeIntelligence
COPY Historical_Knowledge /app/Historical_Knowledge
COPY Issue_Routing /app/Issue_Routing
COPY Skill_classification /app/Skill_classification
COPY services/__init__.py /app/services/__init__.py
COPY services/analyze_api /app/services/analyze_api

ENV PYTHONPATH=/app
WORKDIR /app

EXPOSE 8080
# Use module entrypoint so Railway custom start commands are less fragile
CMD ["python", "-m", "services.analyze_api"]
