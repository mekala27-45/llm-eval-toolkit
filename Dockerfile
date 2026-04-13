FROM python:3.12-slim

# HuggingFace Spaces requires a non-root user
RUN useradd -m -u 1000 user

WORKDIR /app

# Install dependencies first (better caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source
COPY src/ src/
COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir -e .

# Copy app and data
COPY app/ app/
COPY data/ data/

# Switch to non-root user (required by HF Spaces)
USER user

# HuggingFace Spaces requires port 7860
EXPOSE 7860

HEALTHCHECK CMD curl --fail http://localhost:7860/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app/streamlit_app.py", \
    "--server.port=7860", \
    "--server.address=0.0.0.0", \
    "--server.headless=true", \
    "--browser.gatherUsageStats=false"]
