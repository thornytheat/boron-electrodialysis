> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Boron Electrodialysis Desalination Calibration Engine

高盐卤水电渗析提硼与脱盐率微批分片聚合校准服务，完全基于 Python 3.11 标准库实现（零第三方依赖），用于解决盐湖卤水膜堆运行中多机分片汇总、微批重排、酸洗占位掩码、结垢异常膜堆隔离与版本回滚场景下的数值等价与状态一致性问题。

## 本地运行与探测

无需安装任何第三方依赖，在项目根目录下直接使用 Python 3.11 即可运行全量单元测试与命令行探测：

```bash
# 运行标准库 unittest 全量测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 如本机安装了 pytest，也可直接执行
pytest -q

# 运行东/西线高盐卤水示例数据端到端演示（输出结构化 JSON）
PYTHONPATH=src python3 -m boron_electrodialysis.cli demo

# 运行吞吐、P95 延迟与峰值内存基准测试
PYTHONPATH=src python3 -m boron_electrodialysis.cli bench --items 240 --batches 6

# 运行多调度重排等价、延迟撤回、过时版本拦截与线性内存探测
PYTHONPATH=src python3 -m boron_electrodialysis.cli fault-replay

# 启动标准库多线程 HTTP 服务
PYTHONPATH=src python3 -m boron_electrodialysis.cli serve --host 127.0.0.1 --port 8080
```

## 架构与核心模块

整个工程采用严格无环的分层依赖结构，全部业务逻辑划分为 7 个职责独立的子包，位于 `src/boron_electrodialysis/`：

1. `brine_cell_ingest`：膜对遥测接入、因果周期窗口截断（拦截未来时间戳渗透）、酸洗/填充/停用掩码剔除与规范键排序。
2. `ion_flux_align`：面向硼浓度、进水盐度与极限电流密度的平移中心化离散度缩放（避免大基数偏移消去），提供零方差与空膜堆保护以及极化率溢出安全加权。
3. `stack_shard_merge`：基于 `fractions.Fraction` 的定标精确有理数分片归约器，保证单条、微批、整批、乱序、多分片与含占位掩码调度下的位级等价，并支持精确可逆撤回与版本快照恢复。
4. `fouling_quarantine`：结垢与污染异常膜堆识别、平滑衰减与硬隔离仲裁，内置极大/极小电导评分的峰值平移指数归一化及过期版本拦截。
5. `voltage_accum`：脱盐率校准权重微批梯度累加器，具备 L2 范数裁剪、电极倒极衰减调度与膜堆版本门禁。
6. `membrane_wal_store`：基于 SQLite WAL 模式的检查点账本（`membrane_revisions`、`stack_commits`、`fouling_holds`），通过 `BEGIN IMMEDIATE` 实现乐观并发控制、幂等提交键去重、延迟分片撤回与版本回滚。
7. `desalt_verifier`：多调度重排/分片/填充位级等价套件、故障回放验证器及基于 `tracemalloc` 的线性内存界探针。

上层由 `pipeline.py`、`http_api.py` 与 `cli.py` 串联各子系统，详细设计与接口契约见 [docs/DESIGN.md](docs/DESIGN.md)、[docs/SPEC.md](docs/SPEC.md) 与 [docs/OPERATIONS.md](docs/OPERATIONS.md)。

## HTTP API 摘要

服务默认监听 `8080` 端口，提供以下 JSON 接口：

- `GET /healthz`：健康检查与当前活跃膜堆版本号。
- `GET /routes`：返回全部已注册路由说明。
- `GET /api/v1/stacks/revisions`：查询当前 SQLite WAL 账本修订历史、有效结垢隔离记录、精确归约指标与校准权重。
- `POST /api/v1/stacks/commit`：提交一个周期的膜对遥测集合，支持幂等 `batch_key`、乐观并发 `expected_revision`、电极倒极标记 `polarity_reversed` 与微批切分大小 `micro_chunk_size`。同一 `batch_key` 的**相同内容**重试只回放原回执、不重复入账；同一批号携带**改值后内容**重传返回 `409` 内容冲突（需先撤回原批次再传更正数据）。
- `POST /api/v1/stacks/retract`：对已提交的延迟或异常分片执行撤回；基于存活批次的精确有理分片重放，同步重建脱盐统计、校准权重（含倒极衰减节奏）与结垢隔离单，并记录新版本。
- `POST /api/v1/stacks/rollback`：将账本与下游归约器、隔离表及权重累加器原子回滚至指定目标版本。

## 二期演进方向

当前版本聚焦于单机多线程标准库内核与数值等价基线，以下能力预留了清晰扩展点：

1. **多温区电导率温度补偿模型**：在 `ion_flux_align` 中接入卤水温度通道，对 5°C–45°C 季节温差下的极限电流密度进行非线性修正。
2. **跨厂区联邦检查点同步**：基于 `stack_shard_merge` 的可交换精确有理数快照格式，在多条电渗析产线间交换增量分片摘要并合并全局脱盐权重。
3. **在线酸洗周期自适应排程**：结合 `fouling_quarantine` 连续多修订版本的膜电阻斜率，生成建议酸洗窗口与倒极频次策略。

## 容器化部署（可选）

如需在独立容器中运行 HTTP API（宿主机端口 `18423` 映射至容器 `8080`），可使用随附配置：

```bash
docker compose up -d --build
# 停止并清理容器
docker compose down
```
