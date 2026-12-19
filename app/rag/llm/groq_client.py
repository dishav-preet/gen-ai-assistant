"""Groq LLM client wrapper."""

from groq import Groq

from app.config import settings


class GroqClient:
    """Thin wrapper around the Groq chat completions API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else settings.groq_api_key
        self.model = model or settings.groq_model
        self._client: Groq | None = None

    @property
    def client(self) -> Groq:
        """Initialize the Groq client on first use."""
        if not self.api_key:
            raise ValueError("GROQ_API_KEY is missing. Set it in your .env file.")
        if self._client is None:
            self._client = Groq(api_key=self.api_key)
        return self._client

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> str:
        """Send a system and user prompt to Groq and return the assistant text."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
        )
        return (response.choices[0].message.content or "").strip()


groq_client = GroqClient()
