# gpu_manager.py
import os
from fastapi import FastAPI, status
from pydantic import BaseModel
import redis.asyncio as aioredis
from typing import List, Optional, Dict
from pydantic import BaseModel, Field

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/3")
app = FastAPI(title="Distributed GPU Resource Manager", version="1.0.0")
r_db = aioredis.Redis.from_url(REDIS_URL, decode_responses=True, retry_on_timeout=True)
gpu_list = []


class GPUDeviceConfig(BaseModel):
    device_id: str
    pci_bus_id: str
    index: int = Field(ge=0)
    model: str
    memory_total_mb: int = Field(ge=1024)
    compute_capability: str
    supported_features: List[str] = Field(default_factory=list)


class NodeConfig(BaseModel):
    node_id: str
    hostname: str
    ip_address: str
    rack_zone: Optional[str] = None
    driver_version: Optional[str] = None
    cuda_version: Optional[str] = None
    labels: Dict[str, str] = Field(default_factory=dict)
    device: GPUDeviceConfig


class AllocateReq(BaseModel):
    job_id: str
    gpu_count: int = 1  # 支持按数量申请


class ReleaseReq(BaseModel):
    job_id: str
    gpu_list: List[NodeConfig]


def initialize_gpu_pooling():
    # 初始化GPU列表（记录所有可以使用的GPU）
    ...


@app.post("/allocate", status_code=status.HTTP_200_OK)
def allocate_gpus(req: AllocateReq) -> List[NodeConfig]:
    try:
        """
        尝试从gpu_list中申请N个GPU（2<=N<=4，尝试申请过程要加锁）
            如果申请成功做返回对应的GPU信息和成功状态
            如果申请失败则返回失败状态
            
        Attempt to request N GPUs from the `gpu_list` (2 <= N <= 4; locking is required during the request process).
            If the request is successful, return the corresponding GPU information and success status.
            If the request fails, return a failure status.
        """
        ...
    finally:
        # 其他无法预知的异常，返回异常状态并打印日志和trace
        ...


@app.post("/release", status_code=status.HTTP_200_OK)
def release_gpus(req: List[NodeConfig]):
    try:
        """
        释放当前的gpu（释放过程要加锁）
        
        Release the current GPU (locking is required during the release process).
        """
        ...
    finally:
        # 其他无法预知的异常，返回异常状态并打印日志和trace
        ...


@app.post("/heartbeat", status_code=status.HTTP_200_OK)
def update_gpu_status_periodic():
    """
    周期性的检查GPU的状态，以防因为训练导致的机器宕机；及时更新GPU的状态列表

    Periodically check the GPU status to prevent machine crashes caused by training; update the GPU status list promptly.
    """
    ...


@app.get("/status", status_code=status.HTTP_200_OK)
def get_pool_status() -> List[NodeConfig]:
    """
    来自gpu管理面板的请求，查看当前所有GPU的使用情况

    A request from the GPU management panel to view the current usage of all GPUs.
    """
    ...
