# Streamlit Dashboard

LLM Eval Toolkit includes an interactive **5-tab Streamlit dashboard** for running evaluations, exploring results, and generating reports -- all from your browser.

---

## Running Locally

### Install Dependencies

```bash
pip install llm-eval-toolkit[streamlit]
```

### Launch the Dashboard

```bash
streamlit run app/streamlit_app.py
```

The dashboard will open at [http://localhost:8501](http://localhost:8501).

!!! tip "Demo Mode"
    If no API keys are configured, the dashboard automatically runs in **demo mode** with pre-generated data. Look for the blue "Demo Mode" badge in the sidebar.

### Using Docker

```bash
docker compose up
# Open http://localhost:8501
```

---

## Dashboard Tabs

The dashboard is organized into 5 tabs, each serving a distinct purpose.

### Tab 1: Run Evaluation

Run new evaluations directly from the browser.

**Features:**

- Select a benchmark dataset from the dropdown
- Choose models to evaluate
- Configure evaluation dimensions
- Click "Run" and watch results populate in real-time
- Works in demo mode with MockProvider

**Workflow:**

1. Select a dataset (e.g., `math_reasoning`)
2. Choose models (demo mode pre-selects 3 mock models)
3. Click **Run Evaluation**
4. Results appear below with scores and explanations

### Tab 2: Results Explorer

Drill into individual evaluation results.

**Features:**

- Browse results by model and prompt
- View per-prompt scores across all 6 dimensions
- Read the model's response text alongside score explanations
- Filter by category, dimension, or score range

### Tab 3: Leaderboard

Compare models at a glance with an interactive leaderboard.

**Features:**

- Ranked table of all evaluated models
- Overall score and per-dimension breakdowns
- Interactive Plotly charts:
    - Radar chart for multi-dimensional comparison
    - Bar chart for side-by-side scores
    - Heatmap for model-by-dimension matrix
    - Box plots for score distributions

### Tab 4: Human Eval

Manually score model responses and compute inter-annotator agreement.

**Features:**

- Present model responses one at a time for scoring
- Score each dimension on a 1-5 scale
- Add annotator notes
- Compute agreement metrics (Cohen's kappa, Fleiss' kappa, Krippendorff's alpha)

!!! info "Multiple Annotators"
    The Human Eval tab supports multiple annotators. Each annotator's scores are tracked separately, and agreement metrics are computed across all annotators.

### Tab 5: Report Builder

Generate and download evaluation reports.

**Features:**

- Select an evaluation run to export
- Choose output format (HTML, JSON, CSV)
- Preview the report in the browser
- Download the generated file

---

## Sidebar

The sidebar is always visible and shows:

- **Version number** of the toolkit
- **Mode indicator** -- Demo Mode (blue) or API Keys Detected (green)
- **Provider status** -- which providers are available/configured
- **Author links** -- GitHub and LinkedIn

---

## Deployment

### Streamlit Community Cloud

Deploy the dashboard for free on [Streamlit Community Cloud](https://streamlit.io/cloud):

1. Push your repository to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repository
4. Set the main file path to `app/streamlit_app.py`
5. Add any API keys as secrets in the Streamlit Cloud dashboard

!!! warning "Secrets Management"
    On Streamlit Cloud, add API keys via **Settings > Secrets**:

    ```toml
    GEMINI_API_KEY = "your-key-here"
    HUGGINGFACE_TOKEN = "your-token-here"
    ```

### HuggingFace Spaces

Deploy on [HuggingFace Spaces](https://huggingface.co/spaces) with the Streamlit SDK:

1. Create a new Space with SDK = Streamlit
2. Upload the repository files
3. Set `app/streamlit_app.py` as the entry point
4. Add API keys as Space secrets

### Docker (Self-Hosted)

Use the included Docker setup for self-hosted deployment:

```bash
docker compose up -d
```

The Dockerfile uses a multi-stage build for a minimal image:

```dockerfile
FROM python:3.12-slim AS builder
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-cache-dir ".[streamlit]"

FROM python:3.12-slim
WORKDIR /app
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY . .
EXPOSE 8501
ENTRYPOINT ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

The `docker-compose.yml` configuration:

```yaml
services:
  app:
    build:
      context: .
      dockerfile: docker/Dockerfile
    ports:
      - "8501:8501"
    environment:
      - PYTHONPATH=src
    env_file:
      - .env
    restart: unless-stopped
```

!!! tip "Environment Variables"
    Create a `.env` file in the project root with your API keys. The Docker Compose configuration automatically loads it.
