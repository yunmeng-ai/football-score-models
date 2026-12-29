# 足球比分概率预测与滚动回测

给定历史赛果和未来赛程，估计上下半场与全场的比分分布、胜平负概率和期望进球。全场统计覆盖常规 90 分钟及补时，不含加时和点球大战。

## 先运行一个完整样例

使用 Python 3.10 或更高版本。样例使用 8 支虚构球队的双循环赛数据，无需下载比赛数据或配置 API 密钥。

```bash
python scripts/smoke_check.py
```

看到 `SMOKE_CHECK_OK` 后，打开 `reports/sample_predictions.csv` 查看比分预测，或用 `reports/sample_backtest.json` 检查回测指标。`reports/` 是本地生成目录。

## 比较四种模型

[样例比赛](data/raw/sample_matches.csv)包含 14 轮、56 场模拟比赛。先用前 8 场训练，随后每轮先预测、再加入赛果，共评估 48 场。同一开球时刻的比赛成组处理，避免使用当时尚未产生的赛果。

| 模型 | 胜平负 Log Loss ↓ | Brier 分数 ↓ | 比分负对数似然 ↓ |
| --- | ---: | ---: | ---: |
| 独立泊松 | 1.2534 | 0.7658 | 3.4455 |
| Dixon–Coles | 1.2548 | 0.7662 | 3.4466 |
| 泊松 + 时间衰减 | 1.2518 | 0.7656 | 3.4413 |
| Dixon–Coles + 时间衰减 | 1.2532 | 0.7660 | 3.4423 |

在这组模拟数据上，加入时间衰减后，独立泊松模型的胜平负 Log Loss 从 1.2534 降至 1.2518。差值很小，不能据此判断真实比赛中的模型优劣。可以修改 `data/raw/sample_matches.csv` 中的比分，重新运行样例，观察三项指标如何变化。

## 怎样阅读代码

1. [数据校验](src/wc90/validation.py)核对半场与全场比分、赛事归属和赛前快照时间。
2. [特征提取](src/wc90/features.py)估计攻防强度与主客场差异。[模型](src/wc90/model.py)生成进球分布，[概率计算](src/wc90/probability.py)合并两个半场并归一化。
3. [回测](src/wc90/backtest.py)按时间建立训练集和评估集。[测试](tests/test_backtest.py)专门检查同一开球时刻的隔离。
4. [本地界面](src/wc90/gui/)展示已归档的比赛和评估。`sync-catalog` 建立 SQLite 索引，`serve-gui` 启动本地服务。示例预测文件与归档数据库分开管理。

## 自动测试和命令行

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
wc90 --help
wc90 backtest --matches data/raw/sample_matches.csv --min-train-matches 8 --output reports/backtest.json
```

完整测试覆盖数据导入、概率归一化、赛前时间约束、回测和本地界面。

## 样例数据和素材

`data/raw` 和 `data/fixtures` 中的示例球队、赛果、评级和赔率均为模拟数据。`tests/fixtures` 使用两个虚构赛季的 112 场比赛，验证训练样本数量达到门槛后的快照生成逻辑。`k_league_1` 仅指定测试采用的赛制配置。界面背景为绘制的球场与战术路线。

联网导入脚本需要另行配置数据来源，原始采集目录、运行档案、数据库和个人密钥均不随项目分发。
