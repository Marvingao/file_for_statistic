import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 设置总体：指数分布（lambda=1，均值=1，标准差=1）
np.random.seed(42)
population = np.random.exponential(scale=1.0, size=100000)  # 模拟总体
# 启用中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 可视化总体分布（右偏！）
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
sns.histplot(population, bins=100, kde=False, stat='density', color='skyblue')
plt.title('总体分布：指数分布（右偏）')
plt.xlabel('值')

# 模拟抽样：不同样本量下的样本均值分布
sample_sizes = [5, 30, 100]
n_sim = 10000  # 模拟10000次

plt.subplot(1, 2, 2)
for n in sample_sizes:
    sample_means = [np.mean(np.random.choice(population, size=n)) for _ in range(n_sim)]
    sns.histplot(sample_means, bins=50, stat='density', alpha=0.6, label=f'n={n}')

# 叠加理论正态分布（均值=1，标准差=1/sqrt(n)）
x = np.linspace(0.5, 1.5, 200)
for n in sample_sizes:
    from scipy.stats import norm
    plt.plot(x, norm.pdf(x, loc=1, scale=1/np.sqrt(n)), '--', linewidth=2)

plt.title('样本均值的抽样分布（CLT）')
plt.xlabel('样本均值')
plt.legend()
plt.tight_layout()
plt.show()