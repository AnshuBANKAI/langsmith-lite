from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "postgresql://lsl:lsl_dev_password@localhost:5432/langsmith_lite"
    api_key: str = "dev-key"
    price_table_path: str = "config/price_table.yaml"

    class Config:
        env_prefix = "LSL_"


settings = Settings()