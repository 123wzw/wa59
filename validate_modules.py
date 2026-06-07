#!/usr/bin/env python
"""
Quick validation of all modules
"""

import numpy as np
import sys

print("=" * 50)
print("Module Validation")
print("=" * 50)

print("\n[1] Testing ABP Generator...")
try:
    from abp_generator import ABPWaveformGenerator, normalize_waveform, denormalize_waveform
    
    generator = ABPWaveformGenerator(sample_rate=100)
    
    single_pulse, t = generator.generate_single_pulse()
    print(f"    Single pulse length: {len(single_pulse)} samples")
    print(f"    Pulse range: {single_pulse.min():.1f} - {single_pulse.max():.1f} mmHg")
    
    continuous, t = generator.generate_continuous_waveform(duration=5)
    print(f"    Continuous wave length: {len(continuous)} samples (5s @ 100Hz)")
    
    X, y = generator.generate_dataset(n_samples=10, seq_len=200, target_len=50)
    print(f"    Dataset shapes: X={X.shape}, y={y.shape}")
    
    norm_wave, mean, std = normalize_waveform(continuous)
    denorm_wave = denormalize_waveform(norm_wave, mean, std)
    print(f"    Normalization test passed: {np.allclose(continuous, denorm_wave)}")
    
    print("    PASSED")
except Exception as e:
    print(f"    FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[2] Testing Models...")
try:
    import torch
    from models import create_model
    
    seq_len = 200
    target_len = 50
    batch_size = 4
    
    test_input = torch.randn(batch_size, seq_len)
    
    for model_type in ['lstm_simple', 'lstm_encoder_decoder', 'transformer']:
        model = create_model(model_type=model_type, output_len=target_len)
        output = model(test_input)
        expected_shape = (batch_size, target_len)
        if output.shape == expected_shape:
            print(f"    {model_type}: shape={output.shape} - OK")
        else:
            print(f"    {model_type}: shape={output.shape}, expected={expected_shape} - FAILED")
            sys.exit(1)
    
    print("    PASSED")
except Exception as e:
    print(f"    FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[3] Testing Flask app imports...")
try:
    from app import app, predict_waveform, fallback_predict
    print("    Flask app imports OK")
    
    test_wave = np.random.randn(200) * 20 + 100
    pred = fallback_predict(test_wave, 50)
    print(f"    Fallback prediction shape: {len(pred)}")
    print("    PASSED")
except Exception as e:
    print(f"    FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 50)
print("All modules validated successfully!")
print("=" * 50)
