"""
Shared configuration for the LangChain
Customer Support System.

Contains Unity Catalog, Databricks authentication,
and LLM configuration settings.
"""

# ==================================================
# Unity Catalog Configuration
# ==================================================

CATALOG = "dbw_agentic_ai_dev"
SCHEMA = "telco_ai"


# ==================================================
# Databricks Workspace Configuration
# ==================================================

DATABRICKS_HOST = "https://adb-7405609659271635.15.azuredatabricks.net"

SECRET_SCOPE = "agentic-ai-scope"
SECRET_KEY = "databricks-pat"


# ==================================================
# LLM Configuration
# ==================================================

LLM_MODEL = "databricks-meta-llama-3-1-8b-instruct"

LLM_TEMPERATURE = 0.0 
LLM_MAX_TOKENS = 300
LLM_TIMEOUT = 60
LLM_MAX_RETRIES = 2


# Agent execution controls

MAX_LLM_INVOCATIONS = 5
MAX_TOOL_INVOCATIONS = 6
GRAPH_RECURSION_LIMIT = 20
