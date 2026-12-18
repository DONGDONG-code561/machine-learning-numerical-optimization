# 机器学习模型实现与数值优化

这个项目将《Mathematical Theories of Machine Learning》课程中的练习整理为可以统一运行、评估和展示的 Python 项目。重点是把数学模型、算法代码和实验结果联系起来。

[English README](README.md) · [实际运行结果](results/seed42/report.md) · [方法说明](docs/methods.md)

[项目模拟面试问题](docs/interview.md)

## 项目内容

| 模块 | 完成的工作 | 体现的能力 |
| --- | --- | --- |
| 分类 | Iris 二分类、KNN 参数搜索、逻辑回归和多数类基线 | 数据划分、交叉验证、模型评估 |
| 回归 | 线性、多项式和岭回归；比较训练与测试误差 | 特征变换、过拟合分析、正则化 |
| 数值优化 | 用 NumPy 实现梯度下降、最速下降、共轭梯度和 SGD | 将公式转化为算法、检查收敛、与参考解对照 |
| 神经网络 | 手写 XOR 前向／反向传播；Digits 二分类 | 链式法则、网络训练、非线性拟合 |

## 如何运行

在项目根目录打开终端，使用 Python 3.10 或以上版本：

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell 使用：.venv\Scripts\Activate.ps1
python -m pip install -r requirements-tested.txt
python run_experiments.py --experiment all --seed 42 --output artifacts
```

运行结束后查看 `artifacts/report.md`。同目录包含完整指标 `metrics.json` 和各模块的图表。依赖安装好后，实验不需要联网下载数据。

只运行某个模块，或将手写数字任务改为数字 4：

```bash
python run_experiments.py --experiment optimization
python run_experiments.py --experiment neural_networks --digit 4
python -m unittest discover -s tests -v
```

默认目标是“数字 5 与其他数字”。这里使用的是 scikit-learn 的 **Digits 数据集（8 × 8 图像）**。课程文件名中的 MNIST 不作为本项目的数据集名称。

## 结果怎么看

- `results/seed42/` 保存这次整理后代码的实际运行结果；数值可能与原 Notebook 不同。
- 训练集用于拟合和参数选择；测试集用于最终评估。标准化不会提前使用测试数据。
- 数字识别属于类别不均衡的二分类，因此除准确率外，还报告平衡准确率、正类 F1 和多数类基线。
- XOR 只拟合四个真值表输入，不将重复样本划分后的准确率称为泛化能力。
- 特征缩放实验使用“相对于直接最小二乘解的预测 RMSE”比较收敛，避免直接比较不同坐标下的梯度范数。

## 实验亮点

在同一个 3 × 3 正定二次问题上，共轭梯度、最速下降和固定步长梯度下降分别用 3、44 和 80 步达到残差阈值。在最小二乘实验中，标准化将 Hessian 条件数从约 1,060 降到 1.37，达到相同预测误差所需的步数从 30 降到 9。计算开销和实验设置见[方法说明](docs/methods.md#3-numerical-optimization)。

## 如何描述项目经历

建议使用“基于课程练习，整理并扩展机器学习与数值优化实验项目”的表述。项目保留了课程的主要技术内容，并新增模块化结构、梯度检查、自动化测试和结果报告。详细区别见 [来源与改动说明](docs/provenance.md)。
