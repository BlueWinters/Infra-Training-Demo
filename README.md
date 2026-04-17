# Infra-Training-Demo

## 项目概述

`infra-trainning-demo` 是一个基于 Flask、Celery、Redis 和 FastAPI 的分布式训练基础设施示例。项目展示了如何实现数据集上传、训练任务提交、GPU 资源调度、异步任务执行和状态查询。

## 项目特点

- 微服务架构：API 服务、Worker 服务、GPU 资源管理分离
- 异步训练调度：Celery + Redis
- 模型参数验证：Pydantic 数据模型
- 容器化部署：Docker + Docker Compose

## 代码结构

```
infra-trainning-demo/
├── config.py                 # 全局 Redis 配置
├── param.py                  # Pydantic 模型定义
├── docker-compose.yml        # Docker Compose 服务编排
├── app/                      # Flask API 服务
│   ├── app.py                # Flask 路由定义与业务入口
│   ├── config.py             # APP Redis 配置
│   ├── Dockerfile            # Flask 服务镜像构建
│   └── requirements.txt      # Flask 服务依赖
├── node/                     # GPU 资源管理服务
│   └── node_manager.py       # FastAPI 服务实现 GPU 分配、释放、心跳和状态查询
└── worker/                   # Celery Worker 服务
    ├── config.py             # Worker Redis 配置
    ├── tasks.py              # Celery 任务定义与调度逻辑
    ├── Dockerfile            # Worker 服务镜像构建
    └── train/                 # LoRA 训练流程脚本与示例
        ├── train_lora_cli.py
        ├── train_lora_config.py
        ├── train_lora_dataset.py
        ├── train_lora_monitor.py
        ├── train_lora_pipe.py
        ├── eval_lora_pipe.py
        ├── eval_lora_config.py
        └── README.md
```

## 主要组件说明

### 1. Flask API 服务（`app/`）

- `/upload`：上传数据集，支持图片文件或压缩包，并进行解压与校验
- `/process`：提交训练任务，验证训练参数并创建任务记录
- `/status`：查询训练任务状态、进度与结果信息

### 2. Celery Worker（`worker/`）

- `dispatch_training_request`：接收训练请求并尝试调度 GPU 资源
- `poll_waiting_jobs`：轮询等待 GPU 的任务并重新提交
- `train/`：包含 LoRA 训练流程的脚本和参考实现

### 3. GPU 资源管理（`node/`）

- `/allocate`：申请 GPU 资源
- `/release`：释放已占用 GPU
- `/heartbeat`：周期性更新 GPU 状态
- `/status`：查询当前 GPU 池状态

> 当前 `docker-compose.yml` 中只定义了 `app`、`worker` 和 `redis` 服务，`node_manager.py` 需要单独启动。

## 依赖与运行

### 环境要求

- Docker
- Docker Compose
- Python 3.9+（用于本地开发或调试）

### 启动服务

```bash
docker-compose up --build
```

启动后：

- `app`: 运行在 `5000` 端口
- `redis`: 运行在 `6379` 端口
- `worker`: 启动 Celery Worker

### 停止服务

```bash
docker-compose down
```

## API 示例

### 上传数据集

```bash
curl -X POST http://localhost:5000/upload \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user123",
    "dataset_id": "dataset456",
    "zip_path_or_images_path": "/path/to/images.zip"
  }'
```

### 提交训练任务

```bash
curl -X POST http://localhost:5000/process \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user123",
    "dataset_id": "dataset456",
    "config": {
      "base_model": "stabilityai/stable-diffusion-xl-base-1.0",
      "rank": 32,
      "learning_rate": 0.0001,
      "max_steps": 2000,
      "batch_size": 1,
      "gpu_count": 1,
      "enable_xformers": true,
      "auto_retry_on_fail": true,
      "thresholds": 0.8
    },
    "callback_url": "http://example.com/callback"
  }'
```

### 查询训练状态

```bash
curl "http://localhost:5000/status?user_id=user123&job_id=job456"
```

## 配置说明

- `config.py`：全局 Redis 连接配置
- `app/config.py`：Flask 服务 Redis 环境变量
- `worker/config.py`：Worker Redis 环境变量
- `node/node_manager.py`：GPU 管理服务使用 `REDIS_URL`
- `param.py`：训练配置与请求/响应模型定义

## 当前实现状态

- 服务结构已经搭建并定义了主要接口
- 训练参数校验使用 `TrainingConfigSchema`
- `app/app.py`、`worker/tasks.py` 和 `node/node_manager.py` 中存在部分待完成的实现逻辑
- 适合作为分布式训练平台的基础框架与示例

## 参考流程

1. 用户上传数据集到 `/upload`
2. 用户提交训练请求到 `/process`
3. 后端创建训练任务并提交 Celery 队列
4. Worker 尝试分配 GPU 并执行训练
5. 通过 `/status` 查询训练进度和结果

---

如果你需要，我也可以继续帮你补全 `app/app.py`、`worker/tasks.py` 或 `node/node_manager.py` 的具体业务实现。

## 配置说明

- **Redis 配置**：通过环境变量 `REDIS_HOST`, `REDIS_PORT`, `REDIS_DB` 配置
- **训练参数**：在 `param.py` 中定义，支持自定义验证规则
- **GPU 管理**：节点管理器通过 Redis 存储 GPU 状态信息

## 总结

Infra-Test 提供了一个完整的分布式训练基础设施，适用于需要 GPU 资源管理和异步任务处理的 AI 模型训练场景。系统设计注重可扩展性、可靠性和易用性，通过容器化部署简化了环境配置和维护工作。

该项目展示了现代微服务架构在 AI 应用中的实践，包括任务队列、资源调度和状态管理等关键组件，为类似系统的开发提供了参考实现。</content>
<parameter name="filePath">x:\project\infra-test\README.md