# jobs.py - 接口路由区
import flask
import celery
import redis
from typing import *
from config import *
from param import *


# flask app
app_flask = flask.Flask(__name__)
logger = app_flask.logger
# celery app
app_celery = celery.Celery(
    'tasks',
    broker=f'redis://{REDIS_HOST}:6379/0',
    backend=f'redis://@{REDIS_HOST}:6379/1',
    # others
    task_serializer='json',
    result_serializer='json',
    accept_content=['json'],
    timezone='UTC',
    enable_utc=True,
    result_expires=3600,
    # broker_connection_retry_on_startup=True,
)


# check connect to redis
try:
    r = redis.Redis(
        host=REDIS_HOST,
        port=REDIS_PORT,
        db=REDIS_DB,
        decode_responses=True,
        socket_connect_timeout=5,
        socket_timeout=5,
    )
    r.ping()
    app_flask.logger.info("Redis connect success")
except Exception as e:
    app_flask.logger.error(f"Redis connect fail: {e}")
    raise


@app_flask.route('/upload', methods=['POST'])
def upload_and_validate_dataset(
        user_id: str,
        dataset_id: Union[str, None],
        zip_path_or_images_path: Union[List[str], str],
):
    """
    核心流程：
    1.上传图片或者压缩文件
        如果是压缩文件则解压缩，检查每个文件是不是图片文件，删除掉非图片文件
    2.创建数据集
        如果dataset_id已经存在，则将新上传的图片文件和之前的图片文件做合并
        如果dataset_id不存在，则创建新的dataset_id，并返回
    异常处理：
    1.user_id是否存在，如果不存存在则直接返回错误
    2.zip_path_or_images_path如果是压缩文件
        2.1.解压是否成功，否则返回错误状态
        2.2.解压之后检查是否有有效的图片文件，如果没有则返回错误状态；如果文件数量超过限制则返回状态
    3.zip_path_or_images_path如果是图片文件，检查是否有有效的图片文件，如果没有则返回错误状态
    4.如果dataset_id不存在，则创建；
    5.合并dataset

    Core Workflow:
    1. Upload image(s) or a compressed file.
       - If a compressed file is provided, extract it, validate each file as an image, and discard non-image files.
    2. Create/Manage Dataset.
       - If `dataset_id` already exists, merge the newly uploaded images with the existing dataset.
       - If `dataset_id` does not exist, create a new dataset and return the new `dataset_id`.
    Exception & Error Handling:
    1. Validate `user_id`: Return an error immediately if it does not exist.
    2. If `zip_path_or_images_path` is a compressed file:
       2.1. Verify extraction succeeds; otherwise, return an error status.
       2.2. After extraction, check for valid image files. Return an error status if none are found; return a status error if the file count exceeds the limit.
    3. If `zip_path_or_images_path` points to image file(s), verify validity. Return an error status if no valid images are found.
    4. If `dataset_id` does not exist, create it.
    5. Merge the dataset.
    """
    ...


@app_flask.route('/process', methods=['POST'])
def submit_training_job(job_req: CreateJobRequest):
    """
    接收用户点击训练按钮后的请求，并做任务分发。
    1.请求参数与权限校验
        - 验证 payload.config 字段范围与类型合法性
        - 校验 user_id 与 dataset_id 的归属关系，拒绝跨用户训练请求
    2.数据集状态强校验
        - 查询 datasets 表，确认 dataset_id 存在且 status == "READY"
        - 若 status != READY，抛出 400 错误并提示用户重新上传或等待校验完成
    3.创建训练任务记录 (DB)
        - 生成唯一 job_id
        - 写入 training_jobs 表，初始 status="CREATED"，记录 config、dataset_id、user_id
        - 提交事务，确保后续异步任务可追踪该记录
    4.构造并返回即时响应
        - 根据 Celery 投递结果或默认策略，返回 202 Accepted

    Handles the training request triggered by the user clicking the "Train" button and dispatches the task.
    1. Request Parameter & Permission Validation
       - Validate the scope and data type of the `payload.config` field.
       - Verify ownership between `user_id` and `dataset_id`; reject any cross-user training requests.
    2. Strict Dataset Status Validation
       - Query the `datasets` table to confirm the `dataset_id` exists and `status == "READY"`.
       - If `status != "READY"`, return a 400 error prompting the user to re-upload or wait for validation to complete.
    3. Create Training Job Record (DB)
       - Generate a unique `job_id`.
       - Insert a new record into the `training_jobs` table with initial `status="CREATED"`, storing `config`, `dataset_id`, and `user_id`.
       - Commit the transaction to ensure subsequent async tasks can track this record.
    4. Construct & Return Immediate Response
       - Based on the Celery task dispatch result or a default fallback strategy, return a `202 Accepted` response.
    """
    pass


@app_flask.route('/status', methods=['GET'])
async def get_job_status(user_id: str, job_id: str):
    """
    客户端轮询接口：获取训练任务实时状态、进度与产出信息。
    Client polling interface: Obtain real-time status, progress, and output information of training tasks.
    """
    pass
