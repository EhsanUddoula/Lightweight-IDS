import matplotlib.pyplot as plt
import numpy as np

def plot_cl_comparison_all_datasets(save_path='cl_comparison_all_datasets.png'):
    """
    Create comparison plots like CND-IDS Figure 3
    Compares: ADCN, LwF, CND-IDS, and Your Model
    Updated with all 3 datasets: CICIDS2017, X-IIoTID, WUSTL-IIoT
    """
    
    datasets = ['CICIDS2017', 'X-IIoTID', 'WUSTL-IIoT']
    
    # ADCN results
    adcn_avg = [0.38, 0.38, 0.17]  
    adcn_fwd = [0.35, 0.30, 0.13]
    adcn_bwd = [-0.005, -0.002, -0.003]
    
    # LwF results
    lwf_avg = [0.30, 0.52, 0.14]
    lwf_fwd = [0.28, 0.56, 0.24]
    lwf_bwd = [0.002, 0.000, -0.001]
    
    
    # Our model results
    Our_avg = [0.5854, 0.7399, 0.8413]
    Our_fwd = [0.6120, 0.6561, 0.8390]
    Our_bwd = [0.0020, 0.0028, 0.0001]
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    x = np.arange(len(datasets))
    width = 0.2
    
    # Colors
    colors = {
        'ADCN': '#E63946',      # Red
        'LwF': '#F77F00',        # Orange
        'Our Model': '#2E86AB'  # Blue
    }
    
    # ============================================
    # Plot 1: AVG
    # ============================================
    axes[0].bar(x - 1.5*width, adcn_avg, width, label='ADCN', 
                color=colors['ADCN'], edgecolor='black', linewidth=0.8)
    axes[0].bar(x - 0.5*width, lwf_avg, width, label='LwF', 
                color=colors['LwF'], edgecolor='black', linewidth=0.8)
    axes[0].bar(x + 0.5*width, Our_avg, width, label='Our Model', 
                color=colors['Our Model'], edgecolor='black', linewidth=0.8)
    
    axes[0].set_ylabel('AVG', fontsize=14, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(datasets, fontsize=11)
    axes[0].set_ylim([0, 1.0])
    axes[0].legend(loc='upper left', fontsize=10, framealpha=0.9)
    axes[0].grid(axis='y', alpha=0.3, linestyle='--')
    axes[0].set_axisbelow(True)
    
    # ============================================
    # Plot 2: FwdTrans
    # ============================================
    axes[1].bar(x - 1.5*width, adcn_fwd, width, label='ADCN', 
                color=colors['ADCN'], edgecolor='black', linewidth=0.8)
    axes[1].bar(x - 0.5*width, lwf_fwd, width, label='LwF', 
                color=colors['LwF'], edgecolor='black', linewidth=0.8)
    axes[1].bar(x + 0.5*width, Our_fwd, width, label='Our Model', 
                color=colors['Our Model'], edgecolor='black', linewidth=0.8)
    
    axes[1].set_ylabel('FwdTrans', fontsize=14, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(datasets, fontsize=11)
    axes[1].set_ylim([0, 1.0])
    axes[1].legend(loc='upper left', fontsize=10, framealpha=0.9)
    axes[1].grid(axis='y', alpha=0.3, linestyle='--')
    axes[1].set_axisbelow(True)
    
    # ============================================
    # Plot 3: BwdTrans
    # ============================================
    axes[2].bar(x - 1.5*width, adcn_bwd, width, label='ADCN', 
                color=colors['ADCN'], edgecolor='black', linewidth=0.8)
    axes[2].bar(x - 0.5*width, lwf_bwd, width, label='LwF', 
                color=colors['LwF'], edgecolor='black', linewidth=0.8)
    axes[2].bar(x + 0.5*width, Our_bwd, width, label='Our Model', 
                color=colors['Our Model'], edgecolor='black', linewidth=0.8)
    
    axes[2].axhline(y=0, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    axes[2].set_ylabel('BwdTrans', fontsize=14, fontweight='bold')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(datasets, fontsize=11)
    axes[2].set_ylim([-0.02, 0.02])
    axes[2].legend(loc='upper left', fontsize=10, framealpha=0.9)
    axes[2].grid(axis='y', alpha=0.3, linestyle='--')
    axes[2].set_axisbelow(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Saved to {save_path}")


# Generate the plot
plot_cl_comparison_all_datasets(save_path='cl_comparison_all_datasets.png')