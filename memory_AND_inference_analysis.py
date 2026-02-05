import torch
import numpy as np
import time
import sys
from collections import defaultdict

def get_tensor_size_mb(tensor):
    """Get size of tensor in MB"""
    return tensor.element_size() * tensor.nelement() / (1024 ** 2)

def profile_full_model_memory(model, sample_data):
    """
    Profile complete memory usage including:
    - Model parameters
    - Features (encoded representations)
    - Replay buffer
    - EWC Fisher matrices and optimal params
    """
    
    memory_breakdown = {}
    
    # 1. Model Parameters
    param_size = 0
    num_params = 0
    for param in model.cfe.parameters():
        param_size += get_tensor_size_mb(param)
        num_params += param.numel()
    
    memory_breakdown['model_parameters_mb'] = param_size
    memory_breakdown['num_parameters'] = num_params
    
    # 2. Features (sample encoding)
    if isinstance(sample_data, np.ndarray):
        sample_tensor = torch.FloatTensor(sample_data).to(model.device)
    else:
        sample_tensor = sample_data.to(model.device)
    
    with torch.no_grad():
        encoded, _ = model.cfe(sample_tensor)
        memory_breakdown['features_mb'] = get_tensor_size_mb(encoded)
    
    # 3. Replay Buffer
    replay_size = 0
    if hasattr(model, 'replay_buffer'):
        rb = model.replay_buffer
        if hasattr(rb, 'X') and isinstance(rb.X, torch.Tensor):
            replay_size += get_tensor_size_mb(rb.X)
        if hasattr(rb, 'y') and isinstance(rb.y, torch.Tensor):
            replay_size += get_tensor_size_mb(rb.y)
        if hasattr(rb, 'exp_ids') and isinstance(rb.exp_ids, torch.Tensor):
            replay_size += get_tensor_size_mb(rb.exp_ids)

    memory_breakdown['replay_buffer_mb'] = replay_size
    
    # 4. EWC Components (Fisher + Optimal Params)
    ewc_size = 0
    if model.global_fisher is not None:
        for name, fisher in model.global_fisher.items():
            ewc_size += get_tensor_size_mb(fisher)
    
    if model.global_optimal_params is not None:
        for name, param in model.global_optimal_params.items():
            ewc_size += get_tensor_size_mb(param)
    
    memory_breakdown['ewc_mb'] = ewc_size
    
    # 5. Other (threshold, normal_center, etc.)
    other_size = 0
    if model.threshold is not None:
        if isinstance(model.threshold, torch.Tensor):
            other_size += get_tensor_size_mb(model.threshold)
        else:
            other_size += sys.getsizeof(model.threshold) / (1024 ** 2)
    
    if model.normal_center is not None:
        if isinstance(model.normal_center, torch.Tensor):
            other_size += get_tensor_size_mb(model.normal_center)
        else:
            other_size += sys.getsizeof(model.normal_center) / (1024 ** 2)
    
    memory_breakdown['other_mb'] = other_size
    
    # Total
    memory_breakdown['total_mb'] = sum([
        memory_breakdown['model_parameters_mb'],
        memory_breakdown['features_mb'],
        memory_breakdown['replay_buffer_mb'],
        memory_breakdown['ewc_mb'],
        memory_breakdown['other_mb']
    ])
    
    return memory_breakdown


def measure_inference_time(model, sample_data, n_runs=100, batch_size=1):
    """
    Measure inference time with multiple runs
    """
    
    # Prepare data
    if isinstance(sample_data, np.ndarray):
        sample_tensor = torch.FloatTensor(sample_data[:batch_size]).to(model.device)
    else:
        sample_tensor = sample_data[:batch_size].to(model.device)
    
    model.cfe.eval()
    
    # Warmup (important for GPU)
    with torch.no_grad():
        for _ in range(10):
            _ = model.cfe(sample_tensor)
    
    # Actual timing
    times = []
    
    with torch.no_grad():
        for _ in range(n_runs):
            if model.device == 'cuda':
                torch.cuda.synchronize()
            
            start = time.perf_counter()
            encoded, decoded = model.cfe(sample_tensor)
            
            if model.device == 'cuda':
                torch.cuda.synchronize()
            
            end = time.perf_counter()
            times.append((end - start) * 1000)  # Convert to ms
    
    times = np.array(times)
    
    inference_stats = {
        'mean_ms': np.mean(times),
        'std_ms': np.std(times),
        'min_ms': np.min(times),
        'max_ms': np.max(times),
        'median_ms': np.median(times),
        'p95_ms': np.percentile(times, 95),
        'p99_ms': np.percentile(times, 99),
        'batch_size': batch_size,
        'samples_per_second': (batch_size * 1000) / np.mean(times),
        'device': model.device
    }
    
    return inference_stats


def compare_model_efficiency(model, test_data, batch_sizes=[1, 32, 64, 128, 256]):
    """
    Compare efficiency across different batch sizes
    """
    
    results = []
    
    for bs in batch_sizes:
        if bs > len(test_data):
            continue
        
        stats = measure_inference_time(model, test_data, n_runs=50, batch_size=bs)
        
        results.append({
            'batch_size': bs,
            'mean_ms': stats['mean_ms'],
            'throughput': stats['samples_per_second']
        })
    
    return results


def print_memory_report(memory_stats):
    """Pretty print memory breakdown"""
    
    print("\n" + "="*70)
    print("MEMORY USAGE BREAKDOWN")
    print("="*70)
    print(f"Model Parameters:     {memory_stats['model_parameters_mb']:>10.4f} MB ({memory_stats['num_parameters']:,} params)")
    print(f"Features (encoded):   {memory_stats['features_mb']:>10.4f} MB")
    print(f"Replay Buffer:        {memory_stats['replay_buffer_mb']:>10.4f} MB")
    print(f"EWC (Fisher+Params):  {memory_stats['ewc_mb']:>10.4f} MB")
    print(f"Other:                {memory_stats['other_mb']:>10.4f} MB")
    print("-" * 70)
    print(f"TOTAL:                {memory_stats['total_mb']:>10.4f} MB")
    print("="*70)


def print_inference_report(inference_stats):
    """Pretty print inference timing"""
    
    print("\n" + "="*70)
    print("INFERENCE TIME ANALYSIS")
    print("="*70)
    print(f"Device:               {inference_stats['device']}")
    print(f"Batch Size:           {inference_stats['batch_size']}")
    print("-" * 70)
    print(f"Mean:                 {inference_stats['mean_ms']:>10.4f} ms")
    print(f"Std Dev:              {inference_stats['std_ms']:>10.4f} ms")
    print(f"Min:                  {inference_stats['min_ms']:>10.4f} ms")
    print(f"Max:                  {inference_stats['max_ms']:>10.4f} ms")
    print(f"Median:               {inference_stats['median_ms']:>10.4f} ms")
    print(f"95th percentile:      {inference_stats['p95_ms']:>10.4f} ms")
    print(f"99th percentile:      {inference_stats['p99_ms']:>10.4f} ms")
    print("-" * 70)
    print(f"Throughput:           {inference_stats['samples_per_second']:>10.2f} samples/sec")
    print("="*70)