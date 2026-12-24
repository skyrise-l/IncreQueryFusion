# IncreQueryFusion

[IncreQueryFusion: On-demand Data Fusion Framework in Dynamic Data Lakes](https://doi.org/10.14778/3819518.3819532) · PVLDB 19(9), 2032–2044

[Author correction in English](CORRECTION.md) · [中文更正声明](CORRECTION.zh-CN.md)

## Correction to Figures 5(b), 6(b), and 7(b) · 更正与致歉

We sincerely apologize to our readers, reviewers, editors, and fellow researchers. When we submitted the camera-ready version of *IncreQueryFusion*, Figures 5(b), 6(b), and 7(b) in Section 4.5 reported incorrect execution times for the FusionQuery baseline. We discovered this error while organizing and reviewing our experimental results after publication. We take responsibility for the misleading information. Because the plots showed a clear gap in execution time between the two methods, we did not carefully check the three curves against the original timing records. We apologize again for this oversight. The error was inadvertent. We had no intention of fabricating experimental data or overstating the performance of our method. We will review our experimental results more carefully and check each plotted curve against the original timing records before publication.

**This update does not change the paper’s central conclusion that incremental maintenance can reduce repeated fusion work and lower execution costs. The main finding of our comparison with FusionQuery also remains unchanged.** In all three updated figures, IncreQueryFusion’s mean execution time remains substantially lower than that of FusionQuery running on the same query framework. The updated results are also more consistent with the analysis of the role of incremental maintenance in Section 3.3.2 of the paper.

The three updated figures and the full text of the revised paper are available on the [IncreQueryFusion project page](https://github.com/skyrise-l/IncreQueryFusion). We updated the three figures using the original experimental data. We have made all raw FusionQuery timing records used for this update publicly available in the [GitHub repository](https://github.com/skyrise-l/IncreQueryFusion/tree/main/FusionQuery_results). In the incremental experiments, we integrated all baselines into a unified query framework while preserving each method’s original fusion logic. This allowed us to compare the performance of different fusion strategies more directly under dynamic updates. We have uploaded all code for the paper’s main experiments, including the adapters for all baseline methods, to the main project repository. If you have any questions, please feel free to contact us at wenhao.liu@zju.edu.cn.

我们向读者、审稿人、编辑及相关研究者郑重致歉。在定稿阶段，上传论文《IncreQueryFusion》第 4.5 节的图 5(b)、6(b) 和 7(b) 图片时，其中一个baseline FusionQuery的实际执行时间存在数据错误。我们在论文发表后整理和核查实验结果时发现了这一错误。我们对由此造成的误导承担责任。由于两种方法在图中的执行时间差距明显，我们也未仔细核对这三条曲线与原始计时记录是否一致。对此，我们再次致歉。此次误用出于疏忽，我们无意伪造实验数据或夸大性能优势。今后，我们将加强对实验结果的审核，在发布前逐条核对曲线与原始计时记录。

**本次更新不改变论文关于增量维护能够减少重复融合、降低执行开销的核心结论。与 FusionQuery 对比分析的基本论断也没有改变。** 在更新后的三张图中，IncreQueryFusion 的平均执行时间仍明显低于采用同一查询框架的 FusionQuery。更新后的结果也更符合论文第 3.3.2 节对增量维护作用的分析。

更新后的三张图和修订后的论文全文见 [IncreQueryFusion 项目主页](https://github.com/skyrise-l/IncreQueryFusion)。我们根据原始实验数据更新了这三张图。用于此次更新的全部 FusionQuery 原始计时记录已在 [GitHub 项目仓库](https://github.com/skyrise-l/IncreQueryFusion/tree/main/FusionQuery_results) 中公开。在增量实验中，所有Baseline集成到统一查询框架中，同时保留其原有的融合逻辑，以便更直接地比较动态更新环境下不同融合策略的性能，我们已将论文主实验的全部代码及各基线方法的适配代码上传至项目主仓库。如有任何问题，欢迎随时与我们联系（wenhao.liu@zju.edu.cn）。

### Revised figures · 更新后的执行时间图

The dashed olive line shows FusionQuery execution times from the original records. All other curves are unchanged. The logarithmic vertical axis shows time in seconds.

橄榄色虚线是根据原始记录汇总的 FusionQuery 执行时间，红色实线是论文中的 IncreQueryFusion。其余曲线沿用原始点位。纵轴为对数刻度，单位为秒。

#### Figure 5(b) · IncMovie

![Figure 5(b) IncMovie](image/Figure_5b_IncMovie.png)

#### Figure 6(b) · IncStock

![Figure 6(b) IncStock](image/Figure_6b_IncStock.png)

#### Figure 7(b) · IncFlight

![Figure 7(b) IncFlight](image/Figure_7b_IncFlight.png)

## How retrieval and indexing work · 检索与索引

The following implementation notes explain how the project handles different field types. The choice of index depends on the field’s role in the query. The project can load prebuilt indexes when their schema and row ordering match the data snapshot.

- **Vector search.** The data manager builds or loads FAISS indexes for embedding-based retrieval. Column-name vectors support schema matching. Value vectors support semantic searches and entity matching. In the Movie replay, exact title lookup uses a hash map. Existing 768-dimensional title vectors support entity matching through an IVF index and per-bucket indexes. Director values are returned for fusion.
- **Exact identifiers.** Stock symbols and flight identifiers use hash lookups against the main and incremental rows. The Flight adapter matches the target column by name and retrieves actual departure times directly. There is no vector search over flight identifiers or timestamps.
- **Numeric fields.** The loader can maintain a `SortedList` of numeric values with their row IDs. The query utility evaluates numeric predicates directly on values. It does not build a vector index over numeric cell values. A column name such as `open price` can still have an embedding for schema matching. In the Stock replay, the symbol selects the rows and the opening price is the value returned for fusion.

### 字段类型与查询路径

当索引的字段定义、行号顺序与数据快照一致时，可复用已有索引。更换快照或调整字段类型后，需要核对索引与当前数据是否匹配。

- **向量检索。** 对参与向量检索的字段，数据管理模块构建或加载 FAISS 索引。列名向量用于匹配字段，列值向量用于语义检索或实体匹配。Movie 重跑先按片名进行哈希查找，再用已有的 768 维片名向量和 IVF 分桶索引匹配实体，取出导演信息参与融合。
- **标识符精确匹配。** Stock 的股票代码和 Flight 的航班标识通过哈希表查询主数据和增量数据。Flight 适配代码按列名匹配目标字段，直接读取实际起飞时间。航班号和时间值不参与向量近邻搜索。
- **数值字段。** 数值本身不建立向量索引。加载器可用 `SortedList` 保存数值和行号，执行数值条件时直接比较数值。列名和列值分别处理，例如 Stock 可用向量匹配 `open price` 这一列名，实际查询按股票代码定位记录，读取开盘价参与融合。

See the [data manager](dataSystem/dataSource.py), [query utilities](utils/query_utils.py), [Flight preprocessing](preprocessing/emmding_flight.py), [baseline adapter](query/baselineQuerySystem.py), and [fusion implementations](query/baselines.py).

## Project structure · 项目结构

IncreQueryFusion answers queries over changing data sources by retrieving relevant evidence and maintaining fusion results as updates arrive.

IncreQueryFusion 按需检索相关证据，在数据更新时维护融合结果。

- `dataSystem/` — Data loading, indexes, and updates · 数据加载、索引与更新
- `fusion/` — Fusion algorithms and maintenance · 融合算法与维护
- `query/` — Query execution, baselines, and adapters · 查询执行、基线及适配
- `preprocessing/` — Data preparation and embeddings · 数据预处理与嵌入
- `launcher/` — Command-line entry point · 程序入口

## Data and execution · 数据与运行

Download the [project data](https://drive.google.com/open?id=1ZNR7qTGhkSzN4IQq-FigfDF2ZqQuHV-m&usp=drive_fs) and place it under `data/` at the repository root. Set the dataset and configuration paths in `config/config.py` and `SystemFramework/systemFramework.py` for your machine. Check the selected snapshot before launching. The archived public revision sets `TEST_DEBUG = True`, which selects `final_data_emd/` and `final_data_index/`. The incremental replay starts from the initial data and applies the log in order.

将项目数据放入仓库根目录的 `data/`，并按本机环境配置数据路径和基线配置文件路径。启动前请核对当前快照。公开代码中的 `TEST_DEBUG = True` 会选择最终快照。下列命令是项目通用入口。

```bash
python -m launcher.main
```

## Contact · 联系方式

[GitHub Issues](https://github.com/skyrise-l/IncreQueryFusion/issues) · [wenhao.liu@zju.edu.cn](mailto:wenhao.liu@zju.edu.cn)
