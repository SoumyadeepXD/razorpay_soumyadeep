import logging
import requests

from config import config

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_MODEL = config.OLLAMA_MODEL


class OllamaUnavailableError(RuntimeError):
    pass


def generate(prompt: str, model: str = DEFAULT_OLLAMA_MODEL) -> str:
    url = f"{config.OLLAMA_BASE_URL.rstrip('/')}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_predict": 180,
        },
    }

    try:
        response = requests.post(url, json=payload, timeout=config.OLLAMA_TIMEOUT_SECONDS)
        if response.status_code == 200:
            data = response.json()
            return data.get("response", "").strip()

        # Fallback to secondary model if primary 404s
        if response.status_code in (404, 500) and config.OLLAMA_FALLBACK_MODEL and model != config.OLLAMA_FALLBACK_MODEL:
            logger.warning(
                "Model '%s' failed with status %d. Attempting fallback model '%s'",
                model,
                response.status_code,
                config.OLLAMA_FALLBACK_MODEL,
            )
            fallback_payload = {**payload, "model": config.OLLAMA_FALLBACK_MODEL}
            fallback_resp = requests.post(
                url, json=fallback_payload, timeout=config.OLLAMA_TIMEOUT_SECONDS
            )
            if fallback_resp.status_code == 200:
                return fallback_resp.json().get("response", "").strip()

        response.raise_for_status()

    except requests.exceptions.RequestException as err:
        logger.warning("Local Ollama connection failed: %s", str(err))
        raise OllamaUnavailableError(
            f"Local Ollama model unavailable at {config.OLLAMA_BASE_URL}. "
            f"Ensure Ollama is running locally ('ollama run {config.OLLAMA_MODEL}')."
        ) from err

    return ""
