import matplotlib.pyplot as plt
import numpy as np

def plot_cl_comparison_with_baselines(save_path='cl_comparison_with_baselines.png'):
    """
    Create comparison plots like CND-IDS Figure 3
    Compares: ADCN, LwF, CND-IDS, and Your Model
    """
    
    datasets = ['CICIDS2017', 'UNSW-NB15', 'X-IIoTID']
    
    # Data extracted from CND-IDS paper Figure 3
    # ADCN results (approximate from graph)
    adcn_avg = [0.38, 0.55, 0.38]
    adcn_fwd = [0.35, 0.52, 0.30]
    adcn_bwd = [-0.005, 0.001, -0.002]
    
    # LwF results (approximate from graph)
    lwf_avg = [0.30, 0.64, 0.52]
    lwf_fwd = [0.28, 0.70, 0.56]
    lwf_bwd = [0.002, -0.008, 0.000]
    
    # CND-IDS results (approximate from graph)
    cnd_avg = [0.52, 0.71, 0.77]
    cnd_fwd = [0.60, 0.75, 0.75]
    cnd_bwd = [0.005, -0.002, 0.012]
    
    # Your model results
    your_avg = [0.5854, np.nan, 0.7399]  # UNSW-NB15 pending
    your_fwd = [0.6120, np.nan, 0.6561]
    your_bwd = [0.002, np.nan, 0.0028]
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    x = np.arange(len(datasets))
    width = 0.2
    
    # Colors
    colors = {
        'ADCN': '#E63946',      # Red
        'LwF': '#F77F00',        # Orange
        'CND-IDS': '#06A77D',    # Green
        'Our Model': '#2E86AB'  # Blue
    }
    
    # Plot 1: AVG
    axes[0].bar(x - 1.5*width, adcn_avg, width, label='ADCN', 
                color=colors['ADCN'], edgecolor='black', linewidth=0.8)
    axes[0].bar(x - 0.5*width, lwf_avg, width, label='LwF', 
                color=colors['LwF'], edgecolor='black', linewidth=0.8)
    axes[0].bar(x + 0.5*width, cnd_avg, width, label='CND-IDS', 
                color=colors['CND-IDS'], edgecolor='black', linewidth=0.8)
    
    # Only plot your results where available
    your_avg_plot = [v if not np.isnan(v) else 0 for v in your_avg]
    bars_your = axes[0].bar(x + 1.5*width, your_avg_plot, width, label='Our Model', 
                            color=colors['Our Model'], edgecolor='black', linewidth=0.8)
    
    # Hide UNSW-NB15 bar for your model (make it invisible)
    bars_your[1].set_alpha(0)
    
    axes[0].set_ylabel('AVG', fontsize=14, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(datasets, fontsize=11)
    axes[0].set_ylim([0, 1.0])
    axes[0].legend(loc='upper left', fontsize=10, framealpha=0.9)
    axes[0].grid(axis='y', alpha=0.3, linestyle='--')
    axes[0].set_axisbelow(True)
    
    # Plot 2: FwdTrans
    axes[1].bar(x - 1.5*width, adcn_fwd, width, label='ADCN', 
                color=colors['ADCN'], edgecolor='black', linewidth=0.8)
    axes[1].bar(x - 0.5*width, lwf_fwd, width, label='LwF', 
                color=colors['LwF'], edgecolor='black', linewidth=0.8)
    axes[1].bar(x + 0.5*width, cnd_fwd, width, label='CND-IDS', 
                color=colors['CND-IDS'], edgecolor='black', linewidth=0.8)
    
    your_fwd_plot = [v if not np.isnan(v) else 0 for v in your_fwd]
    bars_your2 = axes[1].bar(x + 1.5*width, your_fwd_plot, width, label='Our Model', 
                             color=colors['Our Model'], edgecolor='black', linewidth=0.8)
    bars_your2[1].set_alpha(0)
    
    axes[1].set_ylabel('FwdTrans', fontsize=14, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(datasets, fontsize=11)
    axes[1].set_ylim([0, 1.0])
    axes[1].legend(loc='upper left', fontsize=10, framealpha=0.9)
    axes[1].grid(axis='y', alpha=0.3, linestyle='--')
    axes[1].set_axisbelow(True)
    
    # Plot 3: BwdTrans
    axes[2].bar(x - 1.5*width, adcn_bwd, width, label='ADCN', 
                color=colors['ADCN'], edgecolor='black', linewidth=0.8)
    axes[2].bar(x - 0.5*width, lwf_bwd, width, label='LwF', 
                color=colors['LwF'], edgecolor='black', linewidth=0.8)
    axes[2].bar(x + 0.5*width, cnd_bwd, width, label='CND-IDS', 
                color=colors['CND-IDS'], edgecolor='black', linewidth=0.8)
    
    your_bwd_plot = [v if not np.isnan(v) else 0 for v in your_bwd]
    bars_your3 = axes[2].bar(x + 1.5*width, your_bwd_plot, width, label='Our Model', 
                             color=colors['Our Model'], edgecolor='black', linewidth=0.8)
    bars_your3[1].set_alpha(0)
    
    axes[2].axhline(y=0, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    axes[2].set_ylabel('BwdTrans', fontsize=14, fontweight='bold')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(datasets, fontsize=11)
    axes[2].legend(loc='upper left', fontsize=10, framealpha=0.9)
    axes[2].grid(axis='y', alpha=0.3, linestyle='--')
    axes[2].set_axisbelow(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Saved to {save_path}")


# Generate plot
plot_cl_comparison_with_baselines(save_path='cl_comparison_with_baselines.png')