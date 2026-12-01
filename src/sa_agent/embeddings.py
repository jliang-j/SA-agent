from langchain_openai import OpenAIEmbeddings

from sa_agent.config import settings


def create_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.embedding_api_key or settings.api_key,
        base_url=settings.embedding_base_url or settings.base_url,
        check_embedding_ctx_length=False,
        request_timeout=settings.request_timeout,
        max_retries=0,
        # 单次请求的文本条数；部分平台上限为 20，默认留出余量。
        chunk_size=settings.embedding_batch_size,
    )