# API 文档

## 概述

该项目提供一个基于 FastAPI 的独占式任务管理 API，支持训练任务和评估任务的排队执行。
当前实际入口应用为 `main.py`，可使用 `uvicorn main:app --reload --host 0.0.0.0 --port 8000` 启动服务。

## 运行方式

```bash
cd x:\project\infra-demo
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

## 数据模型

请求体使用 `JobRequest` 模型，字段如下：

- `dataset_dir`：输入图像目录（必须存在）。
- `output_dir`：训练或评估输出目录。
- `base_model`：基础模型路径或名称，默认 `runwayml/stable-diffusion-v1-5`。
- `resolution`：图像分辨率，范围 `64` 到 `1024`。
- `batch_size`：批大小，范围 `1` 到 `32`。
- `epochs`：训练轮数，必须为正整数。
- `learning_rate`：学习率，必须大于 `0`。
- `eval_prompt`：评估提示词，默认 `a photo of a test subject`。

## 接口说明

### GET /health

描述：服务健康检查，返回当前队列和执行状态。

响应示例：

```json
{
  "status": "healthy",
  "exclusive_mode": true,
  "current_task": null,
  "queued_tasks": 0,
  "timestamp": 1700000000.123
}
```

字段说明：

- `status`：服务健康状态。
- `exclusive_mode`：是否启用了独占式执行。
- `current_task`：正在执行的任务 ID，若无任务则为 `null`。
- `queued_tasks`：当前排队数量。
- `timestamp`：响应时间戳。

### POST /train

描述：提交一个训练任务，任务进入独占式队列。

请求 Body 示例：

```json
{
  "dataset_dir": "cache/input_images",
  "output_dir": "cache/output_lora",
  "base_model": "runwayml/stable-diffusion-v1-5",
  "resolution": 512,
  "batch_size": 1,
  "epochs": 1,
  "learning_rate": 0.0001,
  "eval_prompt": "a photo of a test subject"
}
```

成功响应示例：

```json
{
  "task_id": "123e4567-e89b-12d3-a456-426614174000",
  "status": "queued",
  "message": "Task accepted. Will execute after current task finishes.",
  "check_url": "/tasks/123e4567-e89b-12d3-a456-426614174000"
}
```

错误情况：

- 400：当 `dataset_dir` 不存在时返回错误。

### POST /eval

描述：提交一个评估任务，任务进入同样的独占队列。

请求 Body 与 `/train` 相同。

成功响应格式与 `/train` 相同。

错误情况：

- 400：当 `dataset_dir` 不存在时返回错误。

### GET /tasks/{task_id}

描述：查询指定任务状态。

响应示例：

```json
{
  "task_id": "123e4567-e89b-12d3-a456-426614174000",
  "type": "train",
  "status": "running",
  "queue_position": 0,
  "progress": 42.0,
  "message": "Executing",
  "config": {
    "dataset_dir": "cache/input_images",
    "output_dir": "cache/output_lora",
    "base_model": "runwayml/stable-diffusion-v1-5",
    "resolution": 512,
    "batch_size": 1,
    "epochs": 1,
    "learning_rate": 0.0001,
    "eval_prompt": "a photo of a test subject"
  },
  "created_at": 1700000000.123
}
```

错误情况：

- 404：任务 ID 不存在时返回错误。

### POST /tasks/{task_id}/cancel

描述：请求取消指定任务。

成功响应示例：

```json
{
  "task_id": "123e4567-e89b-12d3-a456-426614174000",
  "message": "Cancellation requested"
}
```

错误情况：

- 400：任务已完成、失败、已取消或无法取消时返回错误。

## 运行提示

- 请确保 `dataset_dir` 为有效目录且包含可读取图像文件。
- 训练与评估任务采用独占执行，多个请求会依次排队。
- 本地测试时建议使用小数据集、较低 `epochs` 和 `batch_size`。
- 推荐在 `uvicorn` 启动时使用单工作进程：

```bash
uvicorn main:app --workers 1 --host 0.0.0.0 --port 8000
```
