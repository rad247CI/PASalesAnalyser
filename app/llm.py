"""Minimal OpenAI chat client that returns parsed JSON, with retries."""
import json
import os
import re
import time

import requests


class LLMError(Exception):
    pass


JSON_RETRIES = 1   # a reply that is not valid JSON is asked for again this many times before it is an error


class LLMClient:
    def __init__(self, api_key=None, model=None, base_url=None, temperature=None,
                 timeout=180, max_retries=4):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        temp = os.environ.get("OPENAI_TEMPERATURE", "0") if temperature is None else temperature
        self.temperature = None if str(temp).strip() == "" else float(temp)
        self.timeout = timeout
        self.max_retries = max_retries

    def ready(self):
        return bool(self.api_key)

    def complete_json(self, prompt, transcript):
        if not self.api_key:
            raise LLMError("OPENAI_API_KEY is not set")
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": f"{prompt.rstrip()}\n\n{transcript}"}],
            "response_format": {"type": "json_object"},
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

        last_error, json_retries = None, JSON_RETRIES
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(f"{self.base_url}/chat/completions", json=payload,
                                     headers=headers, timeout=self.timeout)
            except requests.RequestException as e:
                last_error = f"network error: {e}"
            else:
                if resp.status_code == 200:
                    content = resp.json()["choices"][0]["message"]["content"]
                    try:
                        return parse_json(content)
                    except LLMError as e:
                        if not json_retries:   # the retry was not JSON either: give up (and log)
                            raise
                        json_retries -= 1      # Rob: a reply that is not JSON is asked for once more
                        last_error = str(e)
                        continue
                last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                if resp.status_code not in (408, 409, 429, 500, 502, 503, 504):
                    break
            if attempt < self.max_retries:
                time.sleep(min(60, 2 ** attempt * 3))
        raise LLMError(last_error)


def parse_json(content):
    """Parse a JSON object from the model's reply, tolerating code fences or extra text."""
    text = (content or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    raise LLMError(f"reply was not valid JSON: {text[:200]}")
