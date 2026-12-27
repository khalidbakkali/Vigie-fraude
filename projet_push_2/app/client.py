"""Appels de l'interface vers l'API."""

import os

import httpx
import streamlit as st


def call(method: str, path: str, **kwargs):
    base = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
    try:
        response = httpx.request(method, base + path, headers={"X-API-Key": os.getenv("API_KEY", "")}, timeout=120, **kwargs)
    except httpx.HTTPError:
        st.error("L'API ne répond pas. Vérifiez qu'elle est démarrée, puis rechargez la page.")
        st.stop()
    if response.is_success:
        return response.json()
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = None
    st.error(detail if isinstance(detail, str) else f"La demande a échoué (code {response.status_code}).")
    st.stop()
