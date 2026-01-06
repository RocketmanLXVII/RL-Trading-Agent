#!/bin/bash

# Activate virtual environment if it exists
if [ -d ".venv" ]; then
    source .venv/bin/activate
fi

# Ensure dependencies are installed
pip install -r requirements.txt

# Run the server
# --reload enables auto-reload on code changes (useful for dev)
# --host 0.0.0.0 exposes it to the network (required for some setups)
# --port 8000 is the default port
uvicorn src.api.server:app --host 0.0.0.0 --port 8000 --reload
