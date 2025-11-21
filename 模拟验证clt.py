import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import seaborn as sns

# 设置随机种子确保可重复性
np.random.seed(42)
# 启用中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 1. 生成非正态分布数据（指数分布模拟消费金额）
population_size = 100000
population = np.random.exponential(scale=2.0, size=population_size)  # λ=0.5

# 绘制总体分布
plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
sns.histplot(population, bins=50, kde=True)
plt.title('总体分布（指数分布）', fontsize=14)
plt.xlabel('消费金额（万元）', fontsize=12)
plt.ylabel('频数', fontsize=12)
plt.grid(True, alpha=0.3)

# 2. 模拟不同样本量的抽样分布
sample_sizes = [5, 30, 100, 500]
sample_means = {}

for i, n in enumerate(sample_sizes, 1):  # 从1开始
    means = []
    for _ in range(1000):  # 重复抽样1000次
        sample = np.random.choice(population, size=n, replace=True)
        means.append(np.mean(sample))
    
    sample_means[n] = means
    
    plt.subplot(2, 2, i)
    sns.histplot(means, bins=30, kde=True, stat='density')
    
    # 添加正态分布曲线
    mu = np.mean(means)
    sigma = np.std(means, ddof=1)
    x = np.linspace(mu - 3*sigma, mu + 3*sigma, 100)
    plt.plot(x, stats.norm.pdf(x, mu, sigma), 'r-', lw=2, 
             label=f'正态拟合\nμ={mu:.3f}, σ={sigma:.3f}')
    
    plt.title(f'样本量 n={n} 的抽样分布', fontsize=14)
    plt.xlabel('样本均值', fontsize=12)
    plt.ylabel('密度', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('clt_simulation.png', dpi=300, bbox_inches='tight')
plt.show()

# 3. 验证标准化后的分布
n = 30
sample_means_30 = sample_means[n]
standardized_means = (sample_means_30 - np.mean(population)) / (np.std(population, ddof=1) / np.sqrt(n))

plt.figure(figsize=(10, 6))
sns.histplot(standardized_means, bins=30, kde=True, stat='density', label='标准化样本均值')
x = np.linspace(-4, 4, 100)
plt.plot(x, stats.norm.pdf(x, 0, 1), 'r-', lw=2, label='标准正态分布 N(0,1)')
plt.title('标准化后的抽样分布 vs 标准正态分布 (n=30)', fontsize=14)
plt.xlabel('标准化值', fontsize=12)
plt.ylabel('密度', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('standardized_clt.png', dpi=300, bbox_inches='tight')
plt.show()

# 4. QQ图验证正态性
plt.figure(figsize=(10, 6))
stats.probplot(standardized_means, dist="norm", plot=plt)
plt.title('QQ图：标准化样本均值 vs 正态分布', fontsize=14)
plt.grid(True, alpha=0.3)
plt.savefig('qq_plot_clt.png', dpi=300, bbox_inches='tight')
plt.show()

# 5. 计算偏度和峰度来量化正态性
print("\n=== 不同样本量下抽样分布的正态性指标 ===")
for n, means in sample_means.items():
    skewness = stats.skew(means)
    kurtosis = stats.kurtosis(means)
    print(f"样本量 n={n:3d} | 偏度: {skewness:.4f} | 峰度: {kurtosis:.4f} | 均值: {np.mean(means):.4f}")