import time
import celery
import logging
import traceback
from config import *
from param import *

app_celery = celery.Celery(
    'core',
    broker=f'redis://{REDIS_HOST}:6379/0',
    backend=f'redis://@{REDIS_HOST}:6379/1',
    # others
    task_serializer='json',
    result_serializer='json',
    accept_content=['json'],
    timezone='UTC',
    enable_utc=True,
    result_expires=3600,
)

app_celery.autodiscover_tasks()


def check_celery_broker():
    try:
        with app_celery.connection() as conn:
            conn.ensure_connection(max_retries=3)
            print("Broker连接成功")
            return True
    except Exception as e:
        print(f"Broker connect failed: {e}")
        return False


def check_celery_backend():
    try:
        result = app_celery.AsyncResult("non-existent-id")
        print("Backend connected")
        return True
    except Exception as e:
        print(f"Backend connect failed: {e}")
        return False


@app_celery.task
def dispatch_training_request(job_req: CreateJobRequest):
    """
    接收击训练请求。
    请求分配GPU
        - 若 GPU充足，更新job状态为 QUEUED，并链式触发 run_training
        - 若 GPU不足，更新job状态为 WAITING_GPU，并将任务写入数据库，并通过轮询等待GPU资源，直至有空闲

    Receive training request.
    Request GPU allocation.
        - If GPUs are sufficient, update the job status to QUEUED and chain `run_training`.
        - If GPUs are insufficient, update the job status to WAITING_GPU, write the task to the database, and wait for GPU resources through polling until they become available.
    """
    pass


@app_celery.task
def poll_waiting_jobs():
    """
    从数据库查询 status == WAITING_GPU 的任务（按时间排序，限制单次 10 条），将这些任务这重新提交

    Query the database for tasks with status == WAITING_GPU (sorted by time, limited to 10 tasks per query), and resubmit these tasks.
    """
    pass
