"""
Configuration Package
=====================
Centralizes all application settings and prompt definitions.
Separating config from code allows environment-specific tuning
without modifying business logic.
"""

from config.settings import Settings
from config.prompts import SystemPrompts

__all__ = ["Settings", "SystemPrompts"]
