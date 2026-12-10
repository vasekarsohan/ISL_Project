"""Run the VaniSetu React build and API on localhost."""

import uvicorn


if __name__ == "__main__":
    uvicorn.run("signbridge.web:app", host="127.0.0.1", port=8501)
