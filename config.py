import os
from pathlib import Path
from dataclasses import dataclass
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class AppConfig:
    BASE_DIR: Path = BASE_DIR
    DATA_PATH: Path = BASE_DIR / "data" / "failed_payments.csv"
    MODEL_ARTIFACT_DIR: Path = BASE_DIR / "models" / "artifacts"
    MODEL_ARTIFACT_PATH: Path = BASE_DIR / "models" / "artifacts" / "recovery_model.joblib"

    DATABASE_URL: str = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR}/recovery_ledger.db")

    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
    OLLAMA_FALLBACK_MODEL: str = os.getenv("OLLAMA_FALLBACK_MODEL", "qwen2.5:0.5b")
    OLLAMA_TIMEOUT_SECONDS: float = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "30.0"))

    RAZORPAY_KEY_ID: str = os.getenv("RAZORPAY_KEY_ID", "rzp_test_synthetic_key")
    RAZORPAY_KEY_SECRET: str = os.getenv("RAZORPAY_KEY_SECRET", "synthetic_secret_token")
    RAZORPAY_SIMULATION_MODE: bool = os.getenv("RAZORPAY_SIMULATION_MODE", "true").lower() in ("true", "1", "yes")

    HIGH_RECOVERY_THRESHOLD: float = float(os.getenv("HIGH_RECOVERY_THRESHOLD", "0.65"))
    LOW_RECOVERY_THRESHOLD: float = float(os.getenv("LOW_RECOVERY_THRESHOLD", "0.25"))
    HIGH_VALUE_THRESHOLD: float = float(os.getenv("HIGH_VALUE_THRESHOLD", "3000.0"))
    MAX_AUTO_RETRIES: int = int(os.getenv("MAX_AUTO_RETRIES", "3"))
    MAX_FAILURE_TOLERANCE: int = int(os.getenv("MAX_FAILURE_TOLERANCE", "5"))


config = AppConfig()
