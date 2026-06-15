from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
 
 
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
 
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    openai_compat_base_url: str = ""
    openai_compat_api_key: str = ""
 
    judge_provider: str = "anthropic"
    judge_model: str = "claude-haiku-4-5-20251001"
 
    database_url: str = "sqlite+aiosqlite:///./llm_eval.db"
 
    # Hallucination: number of samples for self-consistency
    self_consistency_samples: int = 5
    self_consistency_temperature: float = 0.8
 
    # Injection: max attack variants per category
    injection_variants_per_category: int = 10
 
 
settings = Settings()
 
 