import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib import cm

# 1. DATA GENERATION
np.random.seed(42)
num_assets = 5
num_days = 252 * 3  # 3 years of trading days

# Simulate daily returns (normal dist, realistic mean/std)
means = np.random.uniform(0.0002, 0.0007, num_assets)
stdevs = np.random.uniform(0.01, 0.018, num_assets)
returns = np.random.normal(loc=means, scale=stdevs, size=(num_days, num_assets))

# Convert to cumulative returns (normalized to 1)
cum_returns = np.exp(np.cumsum(returns, axis=0))
cum_returns = cum_returns / cum_returns[0, :]  # Normalize to 1

dates = pd.date_range(end=pd.Timestamp.today(), periods=num_days, freq='B')
df = pd.DataFrame(cum_returns, index=dates, columns=[f'Asset {i+1}' for i in range(num_assets)])

# 2. COLOR SYSTEM
# Use a qualitative colormap for distinct, non-saturated colors
color_map = cm.get_cmap('tab10', num_assets)
colors = [color_map(i) for i in range(num_assets)]

# 3. STYLE
plt.style.use('dark_background')

fig, ax = plt.subplots(figsize=(12, 6))
fig.patch.set_facecolor('#181a1b')
ax.set_facecolor('#181a1b')

# Clean axes
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color('#888')
ax.spines['bottom'].set_color('#888')
ax.tick_params(colors='#aaa', which='both')
ax.yaxis.label.set_color('#aaa')
ax.xaxis.label.set_color('#aaa')

# Minimal grid
ax.grid(True, color='#333', linestyle='--', linewidth=0.5, alpha=0.5)

# 4. ANIMATION
lines = [ax.plot([], [], label=col, color=colors[i], linewidth=2)[0] for i, col in enumerate(df.columns)]

ax.set_xlim(df.index[0], df.index[-1])
ax.set_ylim(df.min().min() * 0.98, df.max().max() * 1.02)
ax.set_xlabel('Date', fontsize=13)
ax.set_ylabel('Cumulative Return', fontsize=13)
ax.set_title('Cumulative Returns of Multiple Assets', fontsize=16, color='#fff', pad=20)
ax.legend(frameon=False, loc='upper left', fontsize=12, labelcolor='#fff')

# Format x-axis for better readability
fig.autofmt_xdate()

# Animation function
def animate(i):
    window = min(i, len(df))
    for j, line in enumerate(lines):
        line.set_data(df.index[:window], df.iloc[:window, j])
    return lines

ani = animation.FuncAnimation(
    fig, animate, frames=len(df), interval=15, blit=True, repeat=False
)

plt.tight_layout()
plt.show()
