import os
from pathlib import Path
import logging


PROJECT_ROOT_PATH = Path(__file__).resolve().parents[2] # TODO: should not be a constant here.

# Logging Configuration
LOG_FOLDER_PATH = PROJECT_ROOT_PATH / "logs"
RUN_LOGS = LOG_FOLDER_PATH / "run.log"
os.makedirs(PROJECT_ROOT_PATH / "logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(RUN_LOGS)]
)

logger = logging.getLogger(__name__)

logger.info(f"PROJECT_ROOT_PATH: {PROJECT_ROOT_PATH}")

