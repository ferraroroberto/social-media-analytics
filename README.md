# Content Performance Predictor

A portfolio-ready, end-to-end data science project to analyze and predict social media content performance. Built for content creators with 2.5+ years of data, this project leverages open-source tools and best practices to deliver actionable insights, predictive analytics, and interactive dashboards.

## 🎯 Overview

This project provides:
- **Performance Prediction:** Forecast post engagement before publishing
- **Repost Analysis:** Predict repost performance based on trends
- **Cross-Platform Comparison:** Analyze content effectiveness across platforms
- **Caption Analyzer:** NLP-driven insights on caption style and engagement
- **Trend Analysis:** Identify and visualize performance patterns

## 🏗️ Project Structure

```
content-performance-predictor/
├── data/                      # Raw, processed, and external data (created at runtime)
│   ├── raw/                   # Raw data files
│   ├── processed/             # Processed data files
│   └── external/              # External data sources
├── src/                       # Source code
│   ├── data/                  # Data loading and processing
│   │   ├── database.py        # Supabase client
│   │   └── data_loader.py     # Data loading utilities
│   ├── features/              # Feature engineering
│   │   ├── feature_engineering.py # Feature creation
│   │   └── feature_ranking.py # Data-driven feature ranking
│   ├── models/                # ML models
│   │   ├── base_model.py      # Base model class
│   │   ├── prediction_models.py # Specific models
│   │   └── model_pipeline.py  # Training/evaluation pipeline helpers
│   ├── api/                   # FastAPI application
│   │   └── prediction_api.py  # REST API
│   ├── utils/                 # Utilities
│   │   └── config.py          # Configuration management
│   ├── constants.py           # Canonical platform / content-type vocabulary
│   └── cli.py                 # Command-line interface
├── dash_app/                  # Dashboard app (Dash)
│   └── app.py                 # Dash application
├── tests/                     # Unit tests + educational demo scripts
├── tools/                     # Operational helper scripts
│   └── supabase_connection_check.py
├── config/                    # Configuration files
│   └── config.yaml            # Main configuration
├── mlflow/                    # MLflow artifacts (created at runtime)
├── models/                    # Trained models (created at runtime)
├── logs/                      # Application logs (created at runtime)
├── requirements.txt           # Python dependencies
├── setup.py                   # Package setup
├── Dockerfile                 # Docker configuration
├── docker-compose.yml         # Docker Compose setup
├── Makefile                   # Development tasks
├── .env.example               # Environment variables template
├── CLAUDE.md                  # AI coding-agent instructions
├── AGENTS.md                  # Pointer to CLAUDE.md for non-Claude agents
├── HOW-TO.md                  # Data science learning walkthrough
├── SUPABASE_SCHEMA.md         # Database schema reference
└── README.md                  # This file
```

## 🛠️ Tech Stack

### Data & Storage
- **Database:** Supabase (PostgreSQL)
- **Data Processing:** pandas, numpy

### Machine Learning
- **Models:** scikit-learn, XGBoost, LightGBM, CatBoost
- **NLP:** TextBlob
- **Experiment Tracking:** MLflow *(scaffolded, not yet wired — server starts but no code logs to it yet)*

### Visualization & Dashboard
- **Visualization:** plotly
- **Dashboard:** Dash, dash-bootstrap-components

### API & Web Framework
- **API:** FastAPI, Uvicorn
- **Validation:** Pydantic
- **HTTP Client:** requests

### Development
- **Code Quality:** black, flake8, pre-commit
- **Testing:** pytest

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Docker (optional)
- Supabase account and project

### 1. Clone and Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/content-performance-predictor.git
cd content-performance-predictor

# Create virtual environment
python -m venv .venv

# Install dependencies
.venv/bin/python -m pip install -r requirements.txt  # POSIX
# .venv\Scripts\python.exe -m pip install -r requirements.txt  # Windows
.venv/bin/python -m pip install -e .  # POSIX
# .venv\Scripts\python.exe -m pip install -e .  # Windows
```

### 2. Environment Configuration

```bash
# Copy environment template
cp .env.example .env

# Edit .env with your Supabase credentials
nano .env
```

Required environment variables:
```bash
# Supabase Configuration
SUPABASE_URL=your_supabase_url_here
SUPABASE_KEY=your_supabase_anon_key_here
SUPABASE_SERVICE_ROLE_KEY=your_supabase_service_role_key_here

# API Configuration
API_HOST=127.0.0.1
API_PORT=8000
API_RELOAD=true

# Dashboard Configuration
DASHBOARD_HOST=127.0.0.1
DASHBOARD_PORT=8050
DASHBOARD_DEBUG=true

# Browser origins allowed to call the API (comma list; default is the dashboard's own origin)
# API_CORS_ORIGINS=http://localhost:8050
```

Both hosts default to loopback (`127.0.0.1`). Set `API_HOST` / `DASHBOARD_HOST` to `0.0.0.0` only on a network you trust; the Docker Compose file already does so inside its containers.

### 3. Run the Application

#### Option A: Using Make (Recommended)

```bash
# Setup development environment
make dev-setup

# Run API server
make run-api

# Run dashboard (in another terminal)
make run-dashboard

# Run MLflow tracking server (scaffolded, not yet wired — server starts but no code logs to it yet)
# make run-mlflow
```

#### Option B: Using Docker

```bash
# Build and run with Docker Compose
docker-compose up --build
```

#### Option C: Manual Execution

```bash
# Run API server
uvicorn src.api.prediction_api:app --host 0.0.0.0 --port 8000 --reload

# Run dashboard
python dash_app/app.py

# Run MLflow server (scaffolded, not yet wired — server starts but no code logs to it yet)
# mlflow server --host 0.0.0.0 --port 5000
```

## 📊 Usage

### API Endpoints

The API provides the following endpoints:

- `GET /` - API information
- `GET /health` - Health check
- `POST /predict` - Predict content engagement
- `POST /analyze-caption` - Analyze caption text
- `POST /best-times` - Get best posting times
- `POST /platform-trends` - Get platform trends
- `GET /models` - List available models
- `GET /models/{model_name}` - Get model detail and summary

#### Example API Usage

```bash
# Predict engagement
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "platform": "linkedin",
    "content_type": "no_video",
    "date": "2023-12-01"
  }'

# Analyze caption
curl -X POST "http://localhost:8000/analyze-caption" \
  -H "Content-Type: application/json" \
  -d '{
    "caption": "Check out this amazing content! #socialmedia #content"
  }'
```

### Dashboard

Access the dashboard at `http://localhost:8050` to:
- Predict content performance
- Analyze captions
- View best posting times
- Explore platform trends

### CLI Usage

```bash
# Train a model
python -m src.cli train --platform linkedin --content-type no_video --model-type xgboost

# Make predictions (not implemented yet — exits non-zero with a clear error;
# use `train` to build models in the meantime)
python -m src.cli predict --platform linkedin --content-type no_video --date 2023-12-01

# Analyze data
python -m src.cli analyze --start-date 2023-01-01 --end-date 2023-12-31
```

## 🔧 Development

### Project Setup

```bash
# Install development dependencies
pip install -r requirements.txt
pip install -e .[dev]

# Setup pre-commit hooks
pre-commit install

# Run tests
make test

# Gate: tests, then the security ratchet
make gate

# Run linting
make lint

# Format code
make format
```

### Security ratchet

`scripts/security_ratchet.py` runs ruff, semgrep, pip-audit and gitleaks against the tree and fails on any finding not in `.ratchets/security.json`, which is empty. `make gate` runs it after the tests; rules and fixes are in `docs/security-ratchet.md`. semgrep, pip-audit and gitleaks run from `PATH`; ruff runs from the interpreter that runs the gate and is installed by `requirements.txt`.

A fix is preferred over a baseline entry. A reviewed false hit carries a `security-exempt: <reason>` comment on or above the flagged line.

Saved models are pickles, so `save_model` writes a `<model>.joblib.sha256` file beside each model and `load_model` refuses a model whose digest is missing or does not match. Retrain a model that predates the digest.

### Adding New Models

1. Create a new model class in `src/models/prediction_models.py`
2. Inherit from `BaseModel`
3. Implement the `_create_model` method
4. Add to the `create_model` factory function

### Adding New Features

1. Add feature engineering logic in `src/features/feature_engineering.py`
2. Update the `FeatureEngineer` class
3. Add unit tests in `tests/test_feature_ranking.py` (pure logic) — `tests/demo_feature_engineering.py` is an interactive educational walkthrough, not a pytest suite

### Database Schema

The project expects the following Supabase tables:

#### `posts` table
- `date` (date) - Primary key
- `post_id_linkedin_no_video` (text)
- `num_likes_linkedin_no_video` (integer)
- `num_comments_linkedin_no_video` (integer)
- `num_reshares_linkedin_no_video` (integer)
- ... (similar columns for other platforms and content types)

#### `profile` table
- `date` (date) - Primary key
- `num_followers_linkedin` (integer)
- `num_followers_instagram` (integer)
- `num_followers_twitter` (integer)
- `num_followers_substack` (integer)
- `num_followers_threads` (integer)

## 📈 Model Performance

The project includes multiple model types:

- **Random Forest:** Good baseline performance, interpretable
- **XGBoost:** High performance, handles non-linear relationships
- **LightGBM:** Fast training, good for large datasets
- **CatBoost:** Handles categorical features well
- **Linear Regression:** Simple baseline, interpretable
- **Ensemble:** Combines multiple models for better performance

## 🚀 Deployment

### Docker Deployment

```bash
# Build image
docker build -t content-performance-predictor .

# Run container
docker run -p 8000:8000 -p 8050:8050 content-performance-predictor
```

### Production Deployment

1. Set up environment variables for production
2. Use a production WSGI server (e.g., Gunicorn)
3. Set up reverse proxy (e.g., Nginx)
4. Configure SSL certificates
5. Set up monitoring and logging

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**Roberto Ferraro**
- LinkedIn: [https://www.linkedin.com/in/ferraroroberto/](https://www.linkedin.com/in/ferraroroberto/)
- Email: roberto.ferraro@gmail.com

## 🙏 Acknowledgments

- Built with ❤️ for automated social media analytics and reporting
- Inspired by the need for data-driven content strategy
- Thanks to the open-source community for the amazing tools

## 📞 Support

For support and questions:
- Open an issue on GitHub
- Contact: roberto.ferraro@gmail.com
- Documentation: [docs/](docs/)

---

**Built with ❤️ for automated social media analytics and reporting**