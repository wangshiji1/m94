"""配置管理模块"""

from soil_sim.config.schema import load_config, validate_config
from soil_sim.config.template_manager import (
    ConfigTemplate,
    TemplateManager,
    initialize_builtin_templates,
    BUILTIN_TEMPLATES,
    TEMPLATE_CATEGORIES,
)

__all__ = [
    "load_config",
    "validate_config",
    "ConfigTemplate",
    "TemplateManager",
    "initialize_builtin_templates",
    "BUILTIN_TEMPLATES",
    "TEMPLATE_CATEGORIES",
]
