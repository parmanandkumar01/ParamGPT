# ParamGPT

## Project Setup

### Make a folder and visit inside that folder 

```bash 
mkdir ParamGPT && cd ParamGPT
```

### project initilize trough python 3.12 
```bash
uv init --python 3.12
```
### create virtual environment  and activate it
```bash
uv venv --python 3.12
source .venv/bin/activate
```

### project structure :

```bash
ParamGPT/
│
├── main.py                         # Application entry point
│
├── src/
│   └── paramgpt/
│       ├── __init__.py
│       ├── app.py                  # Main Streamlit UI
│       ├── config.py               # Environment variables, paths, and constants
│       │
│       ├── core/                   # Backend logic (independent of Streamlit)
│       │   ├── __init__.py
│       │   ├── agent.py            # LangGraph agent and model configuration
│       │   ├── rag.py              # Document processing, chunking, and ChromaDB
│       │   ├── database.py         # SQLite models and database operations
│       │   └── tools.py            # Calculator, RAG, memory, and web search tools
│       │
│       └── components/             # Reusable Streamlit UI components
│           ├── __init__.py
│           ├── chat.py
│           ├── sidebar.py
│           └── file_upload.py
│
├── tests/                          # Automated tests using pytest
│   ├── __init__.py
│   ├── conftest.py                 # Shared fixtures and test configuration
│   │
│   ├── core/                       # Backend unit tests
│   │   ├── test_agent.py
│   │   ├── test_rag.py
│   │   ├── test_database.py
│   │   └── test_tools.py
│   │
│   ├── components/                 # UI component tests
│   │   ├── test_chat.py
│   │   ├── test_sidebar.py
│   │   └── test_file_upload.py
│   │
│   └── test_app.py                 # Main application tests
│
├── data/                           # SQLite database storage
├── uploads/                        # Uploaded documents
├── chroma_db/                      # ChromaDB vector storage
│
├── .streamlit/
│   └── config.toml                 # Streamlit theme and layout settings
│
├── .env                            # Secret API keys
├── .env.example                    # Example environment variables
├── .gitignore                      # Git ignore rules
│
├── high label architecture.png     # Project architecture diagram
├── pyproject.toml                  # Project metadata and dependencies
├── uv.lock                         # Locked dependency versions
├── requirements.txt                # Pip dependencies
├── Dockerfile                      # Docker configuration (optional)
└── README.md                       # Project documentation
```


# Dependency Management Using UV
- important file

| File | Purpose |
| :--- | :--- |
| `pyproject.toml` | Project details aur direct dependencies |
| `uv.lock` | Exact versions of all dependencies |
| `.python-version` | Project's Python version |
| `.venv/` | Virtual environment |
| `requirements.txt` | Optional pip compatibility file |


### activate virtual enviroment
```bash
source .venv/bin/activate
```

### verify python version:
```bash 
python --version
```
### check UV 
```bash 
uv --version 
```
### Add dependencies
```bash
uv add <package name>

# Main application dependencies
# uv add streamlit
# uv add pandas
# uv add numpy
# uv add plotly

# AI and Agentic AI dependencies
# uv add langchain
# uv add langgraph
# uv add langchain-openai

# RAG and Vector Database
# uv add chromadb

# Database
# uv add sqlalchemy

# Environment variables
# uv add python-dotenv


```




### Add development Dependencies
```bash
uv add --dev <development package name >
#example 
# Testing
#uv add --dev pytest

# Code linting and formatting
#uv add --dev ruff

# Static type checking
#uv add --dev ty
```
### Install Dependencies
```bash
uv sync
```

### lock dependency for production setup 
```bash 
uv sync --locked
```


### Run Streamlit Application
```bash
uv run streamlit run <filename.py>
# example : 
#uv run streamlit run main.py
#uv run streamlit run src/paramgpt/app.py

## 
```

### Check Installed Packages
```bash
uv pip list
```
### Project Depedency Tree
```bash
uv tree
```
### Check the version of particular package
```bash
uv pip show streamlit
```
## Update and Upgrade Dependencies

### Update a single package
```bash
uv lock --upgrade-package streamlit
uv sync --locked

```
### Upgrade a single package to a specific version
```bash
uv lock --upgrade-package "streamlit==1.52.0"
uv sync --locked

```
### Upgrade all packages
```bash
uv lock --upgrade
uv sync --locked
```
### Normal dependency synchronization
```bash 
uv sync
```

### Remove dependencies 
```bash 
uv remove <package name>
```

### Remove Development dependency
```bash
uv remove --dev <devtool>
# uv remove --dev pytest
```



## Generate requirements.txt
```bash 
uv export --format requirements.txt --output-file requirements.txt
```
## Run Tests and Code Quality Checks
```bash
# Run automated tests
uv run pytest

# Check code quality
uv run ruff check .

# Format code
uv run ruff format .

# Check Python types
uv run ty check
```

## Lock File and Git Management
```bash
git add pyproject.toml uv.lock
git commit -m "Update project dependencies"
```