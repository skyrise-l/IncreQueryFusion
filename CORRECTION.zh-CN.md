# 关于 IncreQueryFusion 论文中 FusionQuery 执行时间曲线的更正与致歉

我们向读者、审稿人、编辑及相关研究者郑重致歉。在定稿阶段，上传论文《IncreQueryFusion》第 4.5 节的图 5(b)、6(b) 和 7(b) 图片时，其中一个baseline FusionQuery的实际执行时间存在数据错误。我们在论文发表后整理和核查实验结果时发现了这一错误。我们对由此造成的误导承担责任。由于两种方法在图中的执行时间差距明显，我们也未仔细核对这三条曲线与原始计时记录是否一致。对此，我们再次致歉。此次误用出于疏忽，我们无意伪造实验数据或夸大性能优势。今后，我们将加强对实验结果的审核，在发布前逐条核对曲线与原始计时记录。

**本次更新不改变论文关于增量维护能够减少重复融合、降低执行开销的核心结论。与 FusionQuery 对比分析的基本论断也没有改变。** 在更新后的三张图中，IncreQueryFusion 的平均执行时间仍明显低于采用同一查询框架的 FusionQuery。更新后的结果也更符合论文第 3.3.2 节对增量维护作用的分析。

更新后的三张图和修订后的论文全文见 [IncreQueryFusion 项目主页](https://github.com/skyrise-l/IncreQueryFusion)。我们根据原始实验数据更新了这三张图。用于此次更新的全部 FusionQuery 原始计时记录已在 [GitHub 项目仓库](https://github.com/skyrise-l/IncreQueryFusion/tree/main/FusionQuery_results) 中公开。在增量实验中，所有Baseline集成到统一查询框架中，同时保留其原有的融合逻辑，以便更直接地比较动态更新环境下不同融合策略的性能，我们已将论文主实验的全部代码及各基线方法的适配代码上传至项目主仓库。如有任何问题，欢迎随时与我们联系（wenhao.liu@zju.edu.cn）。

**IncreQueryFusion 作者团队**
