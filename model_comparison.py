import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ----------------
# 配置
# ----------------
TIMEKAN_METRICS = 'KAN/TimeKAN/eval_outputs_timekan/metrics.csv'
PATCHTST_METRICS = 'PatchTST/eval_outputs_patchtst/metrics.csv'
CHRONOS_METRICS = 'ChronosX/eval_outputs_chronosx/metrics.csv'
OUTPUT_DIR = './comparison_results'

def load_results():
    """加载三个模型的评估结果"""
    timekan_results = pd.read_csv(TIMEKAN_METRICS)
    patchtst_results = pd.read_csv(PATCHTST_METRICS)
    chronos_results = pd.read_csv(CHRONOS_METRICS)
    
    # 添加模型名称列
    timekan_results['Model'] = 'TimeKAN'
    patchtst_results['Model'] = 'PatchTST'
    chronos_results['Model'] = 'Chronos'
    
    return timekan_results, patchtst_results, chronos_results

def create_comparison_table(timekan_df, patchtst_df, chronos_df):
    """创建详细的对比表格"""
    
    # 合并数据
    combined_df = pd.concat([timekan_df, patchtst_df, chronos_df], ignore_index=True)
    
    # 选择关键指标
    key_metrics = [
        'Correlation', 'Direction_Accuracy', 'Volatility_Ratio', 'IC',
        'MSE', 'MAE', 'MAPE', 'Total_Return_bps', 'Win_Rate', 
        'Sharpe_Ratio', 'Max_Drawdown_bps'
    ]
    
    # 创建对比表
    comparison_table = combined_df[['Model'] + key_metrics].set_index('Model').T
    
    # 找出每个指标的最佳模型
    better_higher = ['Correlation', 'Direction_Accuracy', 'IC', 'Total_Return_bps', 
                    'Win_Rate', 'Sharpe_Ratio']
    better_lower = ['MSE', 'MAE', 'MAPE', 'Max_Drawdown_bps']
    
    comparison_table['Best_Model'] = ''
    comparison_table['Best_Value'] = ''
    
    for metric in comparison_table.index:
        if metric == 'Volatility_Ratio':
            # 对于波动率比率，最接近1.0的最好
            values = comparison_table.loc[metric, ['TimeKAN', 'PatchTST', 'Chronos']]
            deviations = abs(values - 1.0)
            best_model = deviations.idxmin()
            best_value = values[best_model]
        elif metric in better_higher:
            values = comparison_table.loc[metric, ['TimeKAN', 'PatchTST', 'Chronos']]
            best_model = values.idxmax()
            best_value = values[best_model]
        elif metric in better_lower:
            values = comparison_table.loc[metric, ['TimeKAN', 'PatchTST', 'Chronos']]
            best_model = values.idxmin()
            best_value = values[best_model]
        
        comparison_table.loc[metric, 'Best_Model'] = best_model
        comparison_table.loc[metric, 'Best_Value'] = f"{best_value:.6f}"
    
    return comparison_table

def create_visualizations(timekan_df, patchtst_df, chronos_df, comparison_table):
    """创建可视化对比图表"""
    
    # 设置图表样式
    plt.style.use('seaborn-v0_8')
    
    # 创建子图
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle('TimeKAN vs PatchTST vs Chronos: US Treasury 10Y Yield Prediction Comparison', 
                 fontsize=16, fontweight='bold')
    
    # 1. 预测精度对比
    ax1 = axes[0, 0]
    metrics_accuracy = ['Correlation', 'IC', 'Direction_Accuracy']
    timekan_acc = [timekan_df[m].iloc[0] for m in metrics_accuracy]
    patchtst_acc = [patchtst_df[m].iloc[0] for m in metrics_accuracy]
    chronos_acc = [chronos_df[m].iloc[0] for m in metrics_accuracy]
    
    x = np.arange(len(metrics_accuracy))
    width = 0.25
    
    ax1.bar(x - width, timekan_acc, width, label='TimeKAN', alpha=0.8)
    ax1.bar(x, patchtst_acc, width, label='PatchTST', alpha=0.8)
    ax1.bar(x + width, chronos_acc, width, label='Chronos', alpha=0.8)
    ax1.set_xlabel('Metrics')
    ax1.set_ylabel('Score')
    ax1.set_title('Prediction Accuracy Metrics')
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics_accuracy, rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 误差指标对比
    ax2 = axes[0, 1]
    metrics_error = ['MSE', 'MAE', 'MAPE']
    timekan_err = [timekan_df[m].iloc[0] for m in metrics_error]
    patchtst_err = [patchtst_df[m].iloc[0] for m in metrics_error]
    chronos_err = [chronos_df[m].iloc[0] for m in metrics_error]
    
    # 标准化误差指标以便比较
    max_vals = [max(timekan_err[i], patchtst_err[i], chronos_err[i]) for i in range(len(metrics_error))]
    timekan_err_norm = [val/max_vals[i] for i, val in enumerate(timekan_err)]
    patchtst_err_norm = [val/max_vals[i] for i, val in enumerate(patchtst_err)]
    chronos_err_norm = [val/max_vals[i] for i, val in enumerate(chronos_err)]
    
    x = np.arange(len(metrics_error))
    ax2.bar(x - width, timekan_err_norm, width, label='TimeKAN', alpha=0.8)
    ax2.bar(x, patchtst_err_norm, width, label='PatchTST', alpha=0.8)
    ax2.bar(x + width, chronos_err_norm, width, label='Chronos', alpha=0.8)
    ax2.set_xlabel('Metrics')
    ax2.set_ylabel('Normalized Error (Lower is Better)')
    ax2.set_title('Prediction Error Metrics')
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics_error, rotation=45)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. 交易策略对比
    ax3 = axes[0, 2]
    metrics_trading = ['Total_Return_bps', 'Sharpe_Ratio', 'Win_Rate']
    timekan_trading = [timekan_df[m].iloc[0] for m in metrics_trading]
    patchtst_trading = [patchtst_df[m].iloc[0] for m in metrics_trading]
    chronos_trading = [chronos_df[m].iloc[0] for m in metrics_trading]
    
    # 处理负值的Sharpe ratio和Total Return
    # 将Sharpe ratio标准化到0-1范围
    sharpe_values = [timekan_trading[1], patchtst_trading[1], chronos_trading[1]]
    min_sharpe = min(sharpe_values)
    max_sharpe = max(sharpe_values)
    sharpe_range = max_sharpe - min_sharpe if max_sharpe != min_sharpe else 1
    
    timekan_trading_norm = [
        max(0, timekan_trading[0]) / max(abs(timekan_trading[0]), abs(patchtst_trading[0]), abs(chronos_trading[0])) if max(abs(timekan_trading[0]), abs(patchtst_trading[0]), abs(chronos_trading[0])) > 0 else 0,
        (timekan_trading[1] - min_sharpe) / sharpe_range,
        timekan_trading[2]
    ]
    patchtst_trading_norm = [
        max(0, patchtst_trading[0]) / max(abs(timekan_trading[0]), abs(patchtst_trading[0]), abs(chronos_trading[0])) if max(abs(timekan_trading[0]), abs(patchtst_trading[0]), abs(chronos_trading[0])) > 0 else 0,
        (patchtst_trading[1] - min_sharpe) / sharpe_range,
        patchtst_trading[2]
    ]
    chronos_trading_norm = [
        max(0, chronos_trading[0]) / max(abs(timekan_trading[0]), abs(patchtst_trading[0]), abs(chronos_trading[0])) if max(abs(timekan_trading[0]), abs(patchtst_trading[0]), abs(chronos_trading[0])) > 0 else 0,
        (chronos_trading[1] - min_sharpe) / sharpe_range,
        chronos_trading[2]
    ]
    
    x = np.arange(len(metrics_trading))
    ax3.bar(x - width, timekan_trading_norm, width, label='TimeKAN', alpha=0.8)
    ax3.bar(x, patchtst_trading_norm, width, label='PatchTST', alpha=0.8)
    ax3.bar(x + width, chronos_trading_norm, width, label='Chronos', alpha=0.8)
    ax3.set_xlabel('Metrics')
    ax3.set_ylabel('Normalized Score')
    ax3.set_title('Trading Strategy Performance')
    ax3.set_xticks(x)
    ax3.set_xticklabels(['Total Return', 'Sharpe Ratio', 'Win Rate'], rotation=45)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. 雷达图对比
    ax4 = axes[1, 0]
    categories = ['Correlation', 'IC', 'Direction_Acc', 'Low_Error', 'Trading_Perf']
    
    # 标准化指标到0-1范围
    timekan_radar = [
        timekan_df['Correlation'].iloc[0],
        timekan_df['IC'].iloc[0], 
        timekan_df['Direction_Accuracy'].iloc[0],
        1 - (timekan_df['MAE'].iloc[0] / max(timekan_df['MAE'].iloc[0], patchtst_df['MAE'].iloc[0], chronos_df['MAE'].iloc[0])),
        max(0, timekan_df['Sharpe_Ratio'].iloc[0] + 1) / 2  # 调整Sharpe到正值
    ]
    
    patchtst_radar = [
        patchtst_df['Correlation'].iloc[0],
        patchtst_df['IC'].iloc[0],
        patchtst_df['Direction_Accuracy'].iloc[0], 
        1 - (patchtst_df['MAE'].iloc[0] / max(timekan_df['MAE'].iloc[0], patchtst_df['MAE'].iloc[0], chronos_df['MAE'].iloc[0])),
        max(0, patchtst_df['Sharpe_Ratio'].iloc[0] + 1) / 2
    ]
    
    chronos_radar = [
        chronos_df['Correlation'].iloc[0],
        chronos_df['IC'].iloc[0],
        chronos_df['Direction_Accuracy'].iloc[0], 
        1 - (chronos_df['MAE'].iloc[0] / max(timekan_df['MAE'].iloc[0], patchtst_df['MAE'].iloc[0], chronos_df['MAE'].iloc[0])),
        max(0, chronos_df['Sharpe_Ratio'].iloc[0] + 1) / 2
    ]
    
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    timekan_radar += timekan_radar[:1]  # 闭合图形
    patchtst_radar += patchtst_radar[:1]
    chronos_radar += chronos_radar[:1]
    angles += angles[:1]
    
    ax4.plot(angles, timekan_radar, 'o-', linewidth=2, label='TimeKAN')
    ax4.fill(angles, timekan_radar, alpha=0.25)
    ax4.plot(angles, patchtst_radar, 'o-', linewidth=2, label='PatchTST')
    ax4.fill(angles, patchtst_radar, alpha=0.25)
    ax4.plot(angles, chronos_radar, 'o-', linewidth=2, label='Chronos')
    ax4.fill(angles, chronos_radar, alpha=0.25)
    ax4.set_xticks(angles[:-1])
    ax4.set_xticklabels(categories)
    ax4.set_ylim(0, 1)
    ax4.set_title('Overall Performance Radar Chart')
    ax4.legend()
    ax4.grid(True)
    
    # 5. 模型复杂度对比
    ax5 = axes[1, 1]
    models = ['TimeKAN', 'PatchTST', 'Chronos']
    params = [154748, 12329863, 60000000]  # 参数数量 (Chronos T5-small约60M参数)
    colors = ['skyblue', 'lightcoral', 'lightgreen']
    
    bars = ax5.bar(models, params, color=colors, alpha=0.8)
    ax5.set_ylabel('Number of Parameters')
    ax5.set_title('Model Complexity Comparison')
    ax5.grid(True, alpha=0.3)
    ax5.set_yscale('log')  # 使用对数刻度
    
    # 添加数值标签
    for bar, param in zip(bars, params):
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height * 1.1,
                f'{param/1000000:.1f}M', ha='center', va='bottom')
    
    # 6. 胜负统计
    ax6 = axes[1, 2]
    winners = comparison_table['Best_Model'].value_counts()
    colors = ['lightgreen', 'lightblue', 'lightyellow']
    
    wedges, texts, autotexts = ax6.pie(winners.values, labels=winners.index, 
                                      autopct='%1.1f%%', colors=colors[:len(winners)], startangle=90)
    ax6.set_title('Best Model Distribution')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'three_model_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()

def generate_summary_report(comparison_table, timekan_df, patchtst_df, chronos_df):
    """生成总结报告"""
    
    report = []
    report.append("="*80)
    report.append("TimeKAN vs PatchTST vs Chronos: US Treasury 10Y Yield Prediction")
    report.append("="*80)
    report.append("")
    
    # 模型基本信息
    report.append("📊 MODEL SPECIFICATIONS:")
    report.append(f"  TimeKAN Parameters:   154,748")
    report.append(f"  PatchTST Parameters:  12,329,863 (79.7x larger than TimeKAN)")
    report.append(f"  Chronos Parameters:   ~60,000,000 (387.7x larger than TimeKAN)")
    report.append("")
    
    # 关键性能指标
    report.append("🎯 KEY PERFORMANCE METRICS:")
    report.append("")
    
    key_metrics = ['Correlation', 'IC', 'MSE', 'MAE', 'Sharpe_Ratio', 'Total_Return_bps']
    for metric in key_metrics:
        tk_val = comparison_table.loc[metric, 'TimeKAN']
        pt_val = comparison_table.loc[metric, 'PatchTST']
        ch_val = comparison_table.loc[metric, 'Chronos']
        best_model = comparison_table.loc[metric, 'Best_Model']
        
        report.append(f"  {metric}:")
        report.append(f"    TimeKAN:  {tk_val:.6f}")
        report.append(f"    PatchTST: {pt_val:.6f}")
        report.append(f"    Chronos:  {ch_val:.6f}")
        report.append(f"    Best:     {best_model}")
        report.append("")
    
    # 胜负统计
    winners = comparison_table['Best_Model'].value_counts()
    report.append("🏆 OVERALL BEST MODEL STATISTICS:")
    for model, count in winners.items():
        percentage = (count / len(comparison_table)) * 100
        report.append(f"  {model}: {count}/{len(comparison_table)} metrics ({percentage:.1f}%)")
    report.append("")
    
    # 关键发现
    report.append("💡 KEY FINDINGS:")
    report.append("")
    
    # 各模型优势
    for model in ['TimeKAN', 'PatchTST', 'Chronos']:
        model_wins = comparison_table[comparison_table['Best_Model'] == model].index.tolist()
        if model_wins:
            report.append(f"  {model} Advantages:")
            for metric in model_wins:
                report.append(f"    ✓ {metric}")
            report.append("")
    
    # 结论
    report.append("📈 CONCLUSIONS:")
    report.append("")
    
    best_overall = winners.idxmax()
    report.append(f"  🥇 {best_overall} shows the best overall performance")
    
    if best_overall == 'TimeKAN':
        report.append("  🎯 Exceptional efficiency: Best performance with minimal parameters")
        report.append("  💰 Superior parameter efficiency (154K vs 12M vs 60M parameters)")
    elif best_overall == 'Chronos':
        report.append("  🎯 Strong zero-shot performance from pre-training")
        report.append("  💰 Good generalization without task-specific training")
    else:
        report.append("  🎯 Strong performance with transformer architecture")
        report.append("  💰 Good balance of accuracy and model size")
    
    report.append("")
    report.append("🚀 RECOMMENDATIONS:")
    report.append("  • TimeKAN: Best for production (efficiency + accuracy)")
    report.append("  • Chronos: Good for zero-shot applications")
    report.append("  • PatchTST: Solid choice for transformer-based solutions")
    report.append("  • Consider ensemble methods for maximum performance")
    report.append("")
    report.append("="*80)
    
    return "\n".join(report)

def main():
    """主函数"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("Loading model evaluation results...")
    timekan_df, patchtst_df, chronos_df = load_results()
    
    print("Creating comparison table...")
    comparison_table = create_comparison_table(timekan_df, patchtst_df, chronos_df)
    
    print("Generating visualizations...")
    create_visualizations(timekan_df, patchtst_df, chronos_df, comparison_table)
    
    print("Creating summary report...")
    summary_report = generate_summary_report(comparison_table, timekan_df, patchtst_df, chronos_df)
    
    # 保存结果
    comparison_table.to_csv(os.path.join(OUTPUT_DIR, 'three_model_comparison.csv'))
    
    with open(os.path.join(OUTPUT_DIR, 'three_model_summary.txt'), 'w') as f:
        f.write(summary_report)
    
    print("\n" + summary_report)
    
    print(f"\nComparison results saved to: {OUTPUT_DIR}")
    print("Files generated:")
    print("  - three_model_comparison.csv")
    print("  - three_model_comparison.png") 
    print("  - three_model_summary.txt")

if __name__ == '__main__':
    main()
