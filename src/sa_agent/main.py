
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from sa_agent.core import security
from sa_agent.core import store as trace_store
from sa_agent.core.errors import http_status
from sa_agent.embeddings import create_embeddings
from sa_agent.retrieval.ingest import ingest_text_file
from sa_agent.retrieval.qa import answer_question
from sa_agent.retrieval.store import create_persistent_vector_store
from sa_agent.workflows.research import run_research
from sa_agent.workflows.agent import resume_agent, run_agent
from sa_agent import documents

app = FastAPI(
    title="SA-agent · 可核验的 Agent 执行引擎",
    description="模型负责规划，程序负责执行与核验；输出带编号引用、可回溯到原文的回答。",
)
logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def enforce_access(request: Request, call_next):
    """业务接口统一做 API Key 与限流校验；健康检查和静态资源不受影响。"""
    rejection = security.check(request)
    if rejection is not None:
        status, detail = rejection
        return JSONResponse({"detail": detail}, status_code=status)
    return await call_next(request)

DOCUMENTS_DIR = Path("data/documents")
VECTOR_STORE_DIR = Path("data/chroma")
COLLECTION_NAME = "industry_documents"


def _http_error(exc: Exception, fallback: str) -> HTTPException:
    """按错误分类选择状态码；对外只给稳定提示，不暴露内部异常详情。"""
    status = http_status(exc)
    if status == 404:
        detail = "运行记录不存在或无法读取"
    elif status == 503:
        detail = "模型服务暂时不可用，请稍后重试"
    elif status == 422:
        detail = "模型输出不符合要求，请调整问题后重试"
    else:
        detail = fallback
    return HTTPException(status_code=status, detail=detail)


@app.get("/", include_in_schema=False)
def research_page():
    """提供本地研究界面，静态资源路径不依赖启动目录。"""
    return FileResponse(STATIC_DIR / "index.html")


class IngestRequest(BaseModel):
    filename: str = Field(min_length=1)


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1)
    k: int = Field(default=3, ge=1, le=10)


@app.get("/documents")
def document_list():
    """列出资料及实际片段数，不调用远程Embedding接口。"""
    try:
        return documents.list_documents(DOCUMENTS_DIR, VECTOR_STORE_DIR, COLLECTION_NAME)
    except Exception as exc:
        logger.exception("读取文档列表失败")
        raise HTTPException(500, "读取文档列表失败，请检查服务日志") from exc


@app.post("/documents/upload", status_code=201)
def upload_document(file: UploadFile):
    """接收单文件并同步导入，同名不覆盖，失败文件保留以便重试。"""
    try:
        return documents.upload_document(
            DOCUMENTS_DIR, file.filename or "", file.file, VECTOR_STORE_DIR, COLLECTION_NAME,
        )
    except documents.DocumentError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    except Exception as exc:
        logger.exception("文件上传失败")
        raise HTTPException(500, "文件上传失败，请检查服务日志") from exc
    finally:
        file.file.close()


@app.post("/documents/retry")
def retry_document(request: IngestRequest):
    """对已保存的支持格式文档重新执行导入，不重新上传或覆盖文件。"""
    try:
        return documents.import_document(DOCUMENTS_DIR, request.filename, VECTOR_STORE_DIR, COLLECTION_NAME)
    except documents.DocumentError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    except Exception as exc:
        logger.exception("重试文档导入失败")
        raise HTTPException(500, "重试导入失败，请检查服务日志") from exc


@app.post("/documents/delete")
def delete_document(request: IngestRequest):
    """删除资料及其全部片段；文件已删除但索引残留时用于清理孤儿。"""
    try:
        return documents.delete_document(
            DOCUMENTS_DIR, request.filename, VECTOR_STORE_DIR, COLLECTION_NAME,
        )
    except documents.DocumentError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    except Exception as exc:
        logger.exception("删除文档失败")
        raise HTTPException(500, "删除文档失败，请检查服务日志") from exc


@app.get("/health")
def health_check():
    """检查 API 服务是否可响应，不调用模型。"""
    return {"status": "ok"}


@app.get("/traces")
def trace_list(limit: int = 20):
    """列出最近的研究执行记录摘要，按时间倒序，便于定位慢请求。"""
    return {"traces": trace_store.recent(limit)}


@app.get("/traces/{trace_id}")
def trace_detail(trace_id: str):
    """返回单次研究的完整 span 时间线；记录只保留最近若干条。"""
    data = trace_store.get(trace_id)
    if data is None:
        raise HTTPException(404, "执行记录不存在或已被清理")
    return data


@app.post("/documents/ingest")
def ingest_document(request: IngestRequest):
    """导入指定目录内的 TXT 文档。"""
    filename = request.filename.strip()

    if not filename or Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="请提供有效的文件名")

    if not filename.lower().endswith(".txt"):
        raise HTTPException(status_code=400, detail="目前只支持 TXT 文件")

    base_dir = DOCUMENTS_DIR.resolve()
    file_path = (base_dir / filename).resolve()

    if not file_path.is_relative_to(base_dir):
        raise HTTPException(status_code=400, detail="不允许访问指定目录之外的文件")

    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="文档不存在")

    try:
        return ingest_text_file(
            file_path=file_path,
            persist_directory=VECTOR_STORE_DIR,
            collection_name=COLLECTION_NAME,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="文档导入失败，请检查服务日志",
        ) from exc


@app.post("/ask")
def ask_question(request: QuestionRequest):
    """检索本地资料并生成基础问答。"""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    try:
        vector_store = create_persistent_vector_store(
            persist_directory=VECTOR_STORE_DIR,
            collection_name=COLLECTION_NAME,
            embeddings=create_embeddings(),
        )

        return answer_question(
            vector_store=vector_store,
            question=request.question,
            k=request.k,
        )
    except Exception as exc:
        raise _http_error(exc, "问答处理失败，请检查服务日志") from exc

@app.post("/research")
def research_question(request: QuestionRequest):
    """运行固定研究工作流，保留原有接口行为。"""
    #print("收到的问题：", request.question)
    #print("问题字符编码：", [hex(ord(c)) for c in request.question])
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    try:
        
        vector_store = create_persistent_vector_store(
            persist_directory=VECTOR_STORE_DIR,
            collection_name=COLLECTION_NAME,
            embeddings=create_embeddings(),
        )

        return run_research(
            vector_store=vector_store,
            question=request.question,
            k=request.k,
        )
    except Exception as exc:
        raise _http_error(exc, "研究流程执行失败，请检查服务日志") from exc


@app.post("/agent/research")
def agent_research(request: QuestionRequest):
    """由 Agent 组织研究任务与补查，返回回答、证据和行动记录。"""
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")
    try:
        vector_store = create_persistent_vector_store(
            persist_directory=VECTOR_STORE_DIR,
            collection_name=COLLECTION_NAME,
            embeddings=create_embeddings(),
        )
        return run_agent(vector_store=vector_store, question=question, k=request.k)
    except Exception as exc:
        if http_status(exc) >= 500:
            # 4xx 属于调用方问题，不在服务日志里留完整堆栈。
            logger.exception("Agent 研究执行失败")
        raise _http_error(exc, "智能体研究执行失败，请检查服务日志") from exc


@app.post("/runs/{run_id}/resume")
def resume_run(run_id: str):
    """从检查点续跑未完成阶段，并用已收集证据重新生成回答。"""
    try:
        vector_store = create_persistent_vector_store(
            persist_directory=VECTOR_STORE_DIR,
            collection_name=COLLECTION_NAME,
            embeddings=create_embeddings(),
        )
        return resume_agent(vector_store=vector_store, run_id=run_id)
    except Exception as exc:
        if http_status(exc) >= 500:
            logger.exception("续跑失败")
        raise _http_error(exc, "续跑失败，请检查服务日志") from exc
