"""LangChain and LangGraph integration for Wren AI Core."""

from wren_langchain_local._patches import patch_mssql_connector

patch_mssql_connector()

from wren_langchain_local._toolkit import WrenToolkit
from wren_langchain_local.exceptions import (
    MemoryNotEnabledError,
    WrenToolkitInitError,
)

__version__ = "0.2.0"

__all__ = [
    "WrenToolkit",
    "WrenToolkitInitError",
    "MemoryNotEnabledError",
]
