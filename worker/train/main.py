import os
import uuid
import time
import queue
import threading
import logging
from typing import Dict, Optional, Any, Literal
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# ==========================================
# 1. 日志配置
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("lora_exclusive_api")


# ==========================================
# 2. 数据模型
# ==========================================
class JobRequest(BaseModel):
    dataset_dir: str
    output_dir: str
    base_model: str = "runwayml/stable-diffusion-v1-5"
    resolution: int = Field(default=512, ge=64, le=1024)
    batch_size: int = Field(default=1, ge=1, le=32)
    epochs: int = Field(default=1, ge=1)
    learning_rate: float = Field(default=1e-4, gt=0.0)
    eval_prompt: str = "a photo of a test subject"


# ==========================================
# 3. 独占式任务管理器（单线程串行队列）
# ==========================================
class ExclusiveTaskManager:
    def __init__(self):
        self.tasks: Dict[str, Dict[str, Any]] = {}
        self.task_queue = queue.Queue()
        self.lock = threading.RLock()
        self.current_task_id: Optional[str] = None
        self._worker = threading.Thread(target=self._worker_loop, daemon=True, name="exclusive_worker")
        self._worker.start()
        logger.info("Exclusive worker thread started. Only one task runs at a time.")

    def submit(self, job_type: Literal["train", "eval"], config: dict) -> str:
        task_id = str(uuid.uuid4())
        with self.lock:
            self.tasks[task_id] = {
                "task_id": task_id,
                "type": job_type,
                "status": "queued",
                "queue_position": self.task_queue.qsize() + 1,
                "progress": 0.0,
                "message": "Waiting for exclusive slot...",
                "config": {k: v for k, v in config.items() if k != "job_type"},
                "created_at": time.time(),
                "_cancel_flag": threading.Event()
            }
        self.task_queue.put(task_id)
        logger.info(f"Task {task_id} queued. Position: {self.tasks[task_id]['queue_position']}")
        return task_id

    def cancel(self, task_id: str) -> bool:
        with self.lock:
            t = self.tasks.get(task_id)
            if not t or t["status"] in ("completed", "failed", "cancelled"):
                return False
            t["_cancel_flag"].set()
            t["status"] = "cancelling"
            t["message"] = "Cancellation requested"
            return True

    def get_status(self, task_id: str) -> Optional[Dict]:
        with self.lock:
            t = self.tasks.get(task_id)
            if not t: return None
            # 更新排队位置
            if t["status"] == "queued":
                # 计算在队列中的实际位置（简化版，生产可结合 deque）
                t["queue_position"] = max(1, self.task_queue.qsize())
            return {k: v for k, v in t.items() if not k.startswith("_")}

    def _worker_loop(self):
        while True:
            try:
                task_id = self.task_queue.get()  # 阻塞直到有新任务
            except Exception:
                break

            with self.lock:
                t = self.tasks.get(task_id)
                if not t or t["_cancel_flag"].is_set():
                    if t: t.update({"status": "cancelled", "message": "Cancelled before execution"})
                    self.task_queue.task_done()
                    continue

                t.update({"status": "running", "queue_position": 0, "message": "Executing"})
                self.current_task_id = task_id

            try:
                self._execute_task(task_id)
            except KeyboardInterrupt:
                with self.lock:
                    self.tasks[task_id].update({"status": "cancelled", "message": "Stopped by user"})
            except Exception as e:
                logger.error(f"Task {task_id} failed: {e}", exc_info=True)
                with self.lock:
                    self.tasks[task_id].update({"status": "failed", "message": f"Error: {str(e)}"})
            finally:
                with self.lock:
                    self.tasks[task_id].update({"progress": 100.0 if self.tasks[task_id]["status"] == "completed" else 0.0})
                    self.current_task_id = None
                self.task_queue.task_done()

    def _execute_task(self, task_id: str):
        """实际训练/评估逻辑入口（独占执行）"""
        t = self.tasks[task_id]
        logger.info(f"🟢 executing {t['type']} task: {task_id}")

        # 🔄 替换为你的 diffusers 训练/评估代码
        # 示例：模拟训练循环
        if t["type"] == "train":
            from train_lora_pipe import train_pipe
            from train_lora_config import TrainingLoraConfig
            config = TrainingLoraConfig()
            train_pipe(config)
            t['status'] = 'finish'
        else:
            from eval_lora_pipe import evaluate_from_paths
            from eval_lora_config import EvalLoraConfig
            config = EvalLoraConfig()
            evaluate_from_paths(config)
            t['status'] = 'finish'
        logger.info(f"✅ Task {task_id}({t['type']}) completed.")


task_mgr = ExclusiveTaskManager()


# ==========================================
# 4. FastAPI 应用 & 端点
# ==========================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Exclusive LoRA API starting...")
    yield
    logger.info("🛑 Shutting down...")
    # 优雅停止队列（可选）
    # task_mgr.task_queue.put(None)


app = FastAPI(title="Exclusive LoRA Manager", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "exclusive_mode": True,
        "current_task": task_mgr.current_task_id,
        "queued_tasks": task_mgr.task_queue.qsize(),
        "timestamp": time.time()
    }


@app.post("/train", status_code=202)
def submit_job_train(req: JobRequest, job_type: str = 'train'):
    if not os.path.isdir(req.dataset_dir):
        raise HTTPException(400, f"Dataset dir not found: {req.dataset_dir}")

    cfg = req.model_dump()
    cfg["job_type"] = job_type

    # 如果当前有任务在跑，自动进入排队状态
    tid = task_mgr.submit(job_type, cfg)
    return {
        "task_id": tid,
        "status": "queued",
        "message": "Task accepted. Will execute after current task finishes.",
        "check_url": f"/tasks/{tid}"
    }

@app.post("/eval", status_code=202)
def submit_job_eval(req: JobRequest, job_type: str = 'eval'):
    if not os.path.isdir(req.dataset_dir):
        raise HTTPException(400, f"Dataset dir not found: {req.dataset_dir}")

    cfg = req.model_dump()
    cfg["job_type"] = job_type

    # 如果当前有任务在跑，自动进入排队状态
    tid = task_mgr.submit(job_type, cfg)
    return {
        "task_id": tid,
        "status": "queued",
        "message": "Task accepted. Will execute after current task finishes.",
        "check_url": f"/tasks/{tid}"
    }


@app.get("/tasks/{task_id}")
def get_task(task_id: str):
    status = task_mgr.get_status(task_id)
    if not status:
        raise HTTPException(404, "Task not found")
    return status


@app.post("/tasks/{task_id}/cancel")
def cancel_job(task_id: str):
    if task_mgr.cancel(task_id):
        return {"task_id": task_id, "message": "Cancellation requested"}
    raise HTTPException(400, "Task cannot be cancelled")


@app.get("/queue")
def list_queue():
    with task_mgr.lock:
        return {
            "current": task_mgr.current_task_id,
            "waiting_count": task_mgr.task_queue.qsize(),
            "tasks": [t for t in task_mgr.tasks.values() if t["status"] == "queued"]
        }


# ==========================================
# 5. 全局错误处理 & 日志中间件
# ==========================================
@app.exception_handler(HTTPException)
async def http_exc(request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"error": exc.detail, "path": str(request.url)})


@app.exception_handler(Exception)
async def global_exc(request: Request, exc: Exception):
    logger.critical(f"Unhandled: {request.url.path} -> {exc}", exc_info=True)
    return JSONResponse(status_code=500, content={"error": "Internal Server Error"})


@app.middleware("http")
async def log_req(request: Request, call_next):
    start = time.perf_counter()
    resp = await call_next(request)
    logger.info(f"{request.method} {request.url.path} | {resp.status_code} | {(time.perf_counter() - start):.3f}s")
    return resp


# 📦 挂载前端页面（必须放在所有路由之后）
app.mount("/", StaticFiles(directory=".", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)