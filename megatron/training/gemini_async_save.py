# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Gemini compatibility exports for the shared legacy async save machinery."""

from .legacy_async_save import (
    LegacyAsyncSaveManager as GeminiAsyncSaveManager,
    LegacyAsyncSaveRequest as GeminiAsyncSaveRequest,
    capture_legacy_save_state as capture_gemini_save_state,
    get_legacy_async_save_manager,
    validate_legacy_async_save as validate_gemini_async_save,
)


def get_gemini_async_save_manager():
    return get_legacy_async_save_manager("Gemini")
