"""
Module de logging centralisé pour le projet.
"""
import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional

from .config import LOGS_DIR, Config


def setup_logger(
    name: str,
    log_file: Optional[str] = None,
    level: str = Config.LOG_LEVEL,
    console: bool = True
) -> logging.Logger:
    """
    Configure et retourne un logger.
    
    Args:
        name: Nom du logger
        log_file: Nom du fichier de log (optionnel)
        level: Niveau de logging (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        console: Si True, affiche aussi dans la console
    
    Returns:
        Logger configuré
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # Éviter les handlers dupliqués
    if logger.handlers:
        return logger
    
    # Format
    formatter = logging.Formatter(Config.LOG_FORMAT)
    
    # Handler console
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # Handler fichier
    if log_file:
        # Créer un nom de fichier avec timestamp si non spécifié
        if not log_file.endswith('.log'):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = f"{log_file}_{timestamp}.log"
        
        file_handler = logging.FileHandler(LOGS_DIR / log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


class ProgressLogger:
    """Classe pour logger la progression avec des statistiques."""
    
    def __init__(self, logger: logging.Logger, total: int, task_name: str = "Processing"):
        self.logger = logger
        self.total = total
        self.task_name = task_name
        self.current = 0
        self.start_time = datetime.now()
        self.last_log_time = self.start_time
        self.log_interval = 5  # secondes
    
    def update(self, increment: int = 1, force: bool = False):
        """Met à jour la progression."""
        self.current += increment
        now = datetime.now()
        
        # Logger uniquement toutes les X secondes ou si forcé
        if force or (now - self.last_log_time).seconds >= self.log_interval:
            percentage = (self.current / self.total) * 100
            elapsed = (now - self.start_time).total_seconds()
            
            # Estimer le temps restant
            if self.current > 0:
                rate = self.current / elapsed
                remaining = (self.total - self.current) / rate if rate > 0 else 0
                eta_str = f"ETA: {int(remaining)}s"
            else:
                eta_str = "ETA: calculating..."
            
            self.logger.info(
                f"{self.task_name}: {self.current}/{self.total} "
                f"({percentage:.1f}%) - {eta_str}"
            )
            self.last_log_time = now
    
    def complete(self):
        """Marque la tâche comme terminée."""
        elapsed = (datetime.now() - self.start_time).total_seconds()
        self.logger.info(
            f"{self.task_name}: Completed {self.total} items in {elapsed:.1f}s "
            f"({self.total/elapsed:.1f} items/s)"
        )


def log_dict(logger: logging.Logger, data: dict, title: str = "Results", level: str = "INFO"):
    """
    Log un dictionnaire de manière formatée.
    
    Args:
        logger: Logger à utiliser
        data: Dictionnaire à logger
        title: Titre de la section
        level: Niveau de log
    """
    log_func = getattr(logger, level.lower())
    log_func(f"\n{'='*60}")
    log_func(f"{title}")
    log_func(f"{'='*60}")
    
    for key, value in data.items():
        if isinstance(value, dict):
            log_func(f"{key}:")
            for sub_key, sub_value in value.items():
                log_func(f"  {sub_key}: {sub_value}")
        else:
            log_func(f"{key}: {value}")
    
    log_func(f"{'='*60}\n")
