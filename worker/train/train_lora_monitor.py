import json
import threading
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Optional, Dict, Any
from datetime import datetime
import logging


class TrainingProgressMonitor:
    """
    训练进度监控器：内部存储状态 + 提供 HTTP 查询接口
    线程安全设计，支持训练线程与 Web 请求线程并发访问
    """

    def __init__(self):
        self._lock = threading.RLock()  # 可重入锁，保护状态
        self._state: Dict[str, Any] = {
            "status": "initializing",  # initializing | training | paused | completed | error
            "start_time": None,
            "last_update": None,
            "epoch": {"current": 0, "total": 0},
            "step": {"current": 0, "total_per_epoch": 0, "global": 0},
            "loss": {"current": None, "avg_window": [], "smoothed": None},
            "lr": None,
            "checkpoint": {"last_path": None, "last_step": None},
            "metrics": {},  # 自定义扩展指标
            "error": None
        }
        self._server: Optional[HTTPServer] = None
        self._server_thread: Optional[threading.Thread] = None

    def update_step(self, *, epoch: int, total_epochs: int,
                    step: int, global_step: int, loss: float,
                    lr: Optional[float] = None, **extra):
        """每个优化步调用，更新核心指标"""
        with self._lock:
            self._state["status"] = "training"
            self._state["last_update"] = datetime.now().isoformat()
            self._state["epoch"].update({"current": epoch, "total": total_epochs})
            self._state["step"].update({
                "current": step,
                "global": global_step
            })
            self._state["loss"]["current"] = loss
            # 滑动平均计算 (窗口=20)
            window = self._state["loss"]["avg_window"]
            window.append(loss)
            if len(window) > 20:
                window.pop(0)
            self._state["loss"]["smoothed"] = sum(window) / len(window)
            if lr is not None:
                self._state["lr"] = lr
            # 合并额外指标
            self._state["metrics"].update(extra)

    def update_checkpoint(self, checkpoint_path: str, global_step: int):
        """检查点保存时调用"""
        with self._lock:
            self._state["checkpoint"].update({
                "last_path": checkpoint_path,
                "last_step": global_step
            })

    def update_epoch_end(self, epoch: int, global_step: int):
        """Epoch 结束时调用"""
        with self._lock:
            self._state["metrics"][f"epoch_{epoch}_end_step"] = global_step

    def mark_completed(self, final_path: str, total_steps: int):
        """训练成功结束"""
        with self._lock:
            self._state["status"] = "completed"
            self._state["metrics"]["final_path"] = final_path
            self._state["metrics"]["total_steps"] = total_steps
            self._state["last_update"] = datetime.now().isoformat()

    def mark_error(self, error_msg: str):
        """训练异常时调用"""
        with self._lock:
            self._state["status"] = "error"
            self._state["error"] = error_msg
            self._state["last_update"] = datetime.now().isoformat()

    def get_status(self, include_history: bool = False) -> Dict[str, Any]:
        """获取当前状态快照"""
        with self._lock:
            state_copy = json.loads(json.dumps(self._state))  # 深拷贝避免并发修改
            if not include_history:
                state_copy["loss"]["avg_window"] = []  # 隐藏详细历史
            # 计算额外统计
            if self._state["start_time"]:
                elapsed = (datetime.now() - datetime.fromisoformat(self._state["start_time"])).total_seconds()
                state_copy["runtime_seconds"] = round(elapsed, 1)
            return state_copy

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False
