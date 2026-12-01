# 用户策略目录

将你的策略 `.py` 文件或策略说明 `.md` 文档放在此目录下。

- `.py` 文件请遵循 [../STRATEGY_SPEC.md](../STRATEGY_SPEC.md) 的 `generate_target_leverage(df)` 接口，运行：
  ```bash
  python3 -m ndx_bench.cli eval --strategy strategies_user/<your_strategy>.py
  ```
- `.md` 文档请包含信号定义、仓位映射与风控规则，交由 Agent 转译为 `.py` 后运行评测对比。
