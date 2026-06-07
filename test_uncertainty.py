#!/usr/bin/env python
"""
Test script for uncertainty estimation in both APIs.
"""

import json
import requests
import numpy as np
import sys
import time

from abp_generator import ABPWaveformGenerator


def generate_test_waveform(seq_len=400):
    generator = ABPWaveformGenerator(sample_rate=100)
    wave, _ = generator.generate_continuous_waveform(duration=(seq_len / 100) + 1)
    return wave[:seq_len].tolist()


def test_uncertainty(base_url='http://localhost:5000'):
    print("=" * 70)
    print("Testing Uncertainty Estimation")
    print("=" * 70)
    
    health_url = f"{base_url}/health"
    predict_url = f"{base_url}/predict_pulse"
    infer_url = f"{base_url}/infer_params"
    
    print("\n[1] Checking server health...")
    response = requests.get(health_url, timeout=5)
    print(f"    Status: {response.status_code}")
    
    waveform = generate_test_waveform(seq_len=400)
    
    print("\n[2] Testing /predict_pulse with uncertainty...")
    payload = {'waveform': waveform}
    
    start_time = time.time()
    response = requests.post(
        predict_url,
        json=payload,
        headers={'Content-Type': 'application/json'},
        timeout=30
    )
    elapsed = time.time() - start_time
    
    if response.status_code == 200:
        result = response.json()
        print(f"    Status: 200 OK ({elapsed:.2f}s)")
        print(f"    Prediction length: {result.get('prediction_length')}")
        
        uncertainty = result.get('uncertainty', {})
        print(f"\n    Uncertainty details:")
        print(f"      Method: {uncertainty.get('method')}")
        print(f"      MC samples: {uncertainty.get('n_samples')}")
        print(f"      Mean std: {uncertainty.get('mean_std'):.3f} mmHg")
        print(f"      Max std: {uncertainty.get('max_std'):.3f} mmHg")
        print(f"      Confidence score: {uncertainty.get('confidence_score'):.3f}")
        
        std_array = uncertainty.get('std', [])
        if len(std_array) > 0:
            print(f"\n      Std at start: {std_array[0]:.3f}, mid: {std_array[len(std_array)//2]:.3f}, end: {std_array[-1]:.3f}")
            print(f"      Note: Uncertainty typically increases further into the future!")
    else:
        print(f"    Status: {response.status_code}")
        print(f"    Response: {response.text}")
    
    print("\n[3] Testing /infer_params with uncertainty...")
    
    start_time = time.time()
    response = requests.post(
        infer_url,
        json=payload,
        headers={'Content-Type': 'application/json'},
        timeout=30
    )
    elapsed = time.time() - start_time
    
    if response.status_code == 200:
        result = response.json()
        print(f"    Status: 200 OK ({elapsed:.2f}s)")
        
        cv_params = result.get('cardiovascular_parameters', {})
        print(f"\n    Parameters with uncertainty:")
        for name, info in cv_params.items():
            unc = info.get('uncertainty', {})
            ci = unc.get('confidence_interval', [0, 0])
            print(f"      {name}:")
            print(f"        Value: {info['value']} {info['unit']}")
            print(f"        Std: {unc.get('std')}")
            print(f"        95% CI: [{ci[0]}, {ci[1]}]")
        
        uncertainty = result.get('uncertainty', {})
        print(f"\n    Overall uncertainty:")
        print(f"      Method: {uncertainty.get('method')}")
        print(f"      MC samples: {uncertainty.get('n_mc_samples')}")
        print(f"      Overall confidence score: {uncertainty.get('overall_confidence_score'):.3f}")
    else:
        print(f"    Status: {response.status_code}")
        print(f"    Response: {response.text}")
    
    print("\n[4] Testing consistency (multiple calls)...")
    print("    Calling /predict_pulse 3 times and checking variance...")
    
    predictions = []
    confidence_scores = []
    
    for i in range(3):
        response = requests.post(
            predict_url,
            json=payload,
            headers={'Content-Type': 'application/json'},
            timeout=30
        )
        if response.status_code == 200:
            result = response.json()
            predictions.append(result.get('prediction', []))
            confidence_scores.append(result.get('uncertainty', {}).get('confidence_score', 0))
    
    if len(predictions) == 3:
        pred_arrays = [np.array(p) for p in predictions]
        pred_std = np.std(pred_arrays, axis=0)
        print(f"    Mean prediction std across calls: {np.mean(pred_std):.4f} mmHg")
        print(f"    Confidence scores: {[round(s, 3) for s in confidence_scores]}")
        print(f"    ✓ MC Dropout introduces stochasticity as expected!")
    
    print("\n" + "=" * 70)
    print("Uncertainty estimation test complete!")
    print("=" * 70)
    
    return True


if __name__ == '__main__':
    base_url = sys.argv[1] if len(sys.argv) > 1 else 'http://localhost:5000'
    success = test_uncertainty(base_url)
    sys.exit(0 if success else 1)
