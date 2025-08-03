from zai import ZaiClient
from langchain.llms.base import LLM
from config import Config
from typing import Optional, List, Dict, Any
from pydantic import Field

class ZAILLM(LLM):
    client: ZaiClient = Field(default=None)
    model: str = "glm-4.5-flash"  # Changed to free model
    temperature: float = 0.7
    max_tokens: int = 4096
    thinking_type: str = "enabled"

    def __init__(self, api_key: str, **kwargs):
        # Initialize the ZaiClient
        zai_client = ZaiClient(api_key=api_key)
        # Pass client to Pydantic model explicitly
        super().__init__(client=zai_client, **kwargs)

    @property
    def _llm_type(self) -> str:
        return "zai"

    def _call(self, prompt: str, stop: Optional[List[str]] = None, **kwargs) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                thinking={"type": self.thinking_type},
                stream=False
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"ZAI API error: {str(e)}")
            raise

    async def _acall(self, prompt: str, stop: Optional[List[str]] = None, **kwargs) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                thinking={"type": self.thinking_type},
                stream=False
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"ZAI API error: {str(e)}")
            raise

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "thinking_type": self.thinking_type
        }

def get_llm():
    return ZAILLM(api_key=Config.ZAI_API_KEY)