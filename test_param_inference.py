#!/usr/bin/env python
"""
Test script for the parameter inference API (/infer_params).
"""

import json
import requests
import numpy as np
import sys
import time

from cardiovascular_model import CardiovascularForwardModel


def generate_test_waveform_with_params(seq_len=400):
    """生成带有已知参数的测试波形"""
    forward_model = CardiovascularForwardModel(sample_rate=100)
    
    hr = np.random.uniform(65, 95)
    sv = np.random.uniform(60, 95)
    svr = np.random.uniform(900, 1500)
    ac = np.random.uniform(1.0, 2.2)
    
    wave, _ = forward_model.generate_waveform_from_params(
        heart_rate=hr,
        stroke_volume=sv,
        systemic_vascular_resistance=svr,
        arterial_compliance=ac,
        duration=(seq_len / 100) + 1.0,
        noise_level=1.0
    )
    
    start_idx = np.random.randint(0, len(wave) - seq_len)
    wave_segment = wave[start_idx:start_idx + seq_len]
    
    true_params = {
        'heart_rate': hr,
        'stroke_volume': sv,
        'systemic_vascular_resistance': svr
    }
    
    return wave_segment.tolist(), true_params


def test_param_inference(base_url='http://localhost:5000'):
    print("=" * 70)
    print("Testing Cardiovascular Parameter Inference API")
    print("=" * 70)
    
    health_url = f"{base_url}/health"
    infer_url = f"{base_url}/infer_params"
    
    print("\n[1] Testing /health endpoint...")
    try:
        response = requests.get(health_url, timeout=5)
        if response.status_code == 200:
            health_data = response.json()
            print(f"    Status: {response.status_code} OK")
            print(f"    Prediction model: {health_data.get('prediction_model_type')} (loaded: {health_data.get('prediction_model_loaded')})")
            print(f"    Param model: {health_data.get('param_model_type')} (loaded: {health_data.get('param_model_loaded')})")
        else:
            print(f"    Status: {response.status_code}")
            return False
    except Exception as e:
        print(f"    ERROR: {e}")
        return False
    
    print("\n[2] Testing /infer_params endpoint with generated waveforms...")
    
    test_cases = [
        ("Short waveform", 100),
        ("Medium waveform", 200),
        ("Standard waveform", 400),
        ("Long waveform", 800)
    ]
    
    for name, seq_len in test_cases:
        print(f"\n  Test: {name} (length={seq_len})")
        
        waveform, true_params = generate_test_waveform_with_params(seq_len)
        payload = {'waveform': waveform}
        
        try:
            start_time = time.time()
            response = requests.post(
                infer_url,
                json=payload,
                headers={'Content-Type': 'application/json'},
                timeout=10
            )
            elapsed = time.time() - start_time
            
            if response.status_code == 200:
                result = response.json()
                print(f"    Status: 200 OK ({elapsed:.2f}s)")
                print(f"    Model type: {result.get('model_type')}")
                
                cv_params = result.get('cardiovascular_parameters', {})
                print(f"\n    Inferred Parameters:")
                for key, info in cv_params.items():
                    print(f"      {key}: {info['value']} {info['unit']} (normal range: {info['normal_range']})")
                
                print(f"\n    Waveform Features:")
                wf_features = result.get('waveform_features', {})
                for key, val in wf_features.items():
                    print(f"      {key}: {val}")
                
                print(f"\n    True Parameters (for reference):")
                print(f"      heart_rate: {true_params['heart_rate']:.2f} bpm")
                print(f"      stroke_volume: {true_params['stroke_volume']:.2f} mL")
                print(f"      systemic_vascular_resistance: {true_params['systemic_vascular_resistance']:.2f} dyn·s·cm^-5")
                
            else:
                print(f"    Status: {response.status_code}")
                print(f"    Response: {response.text}")
                
        except Exception as e:
            print(f"    ERROR: {e}")
    
    print("\n[3] Testing error cases...")
    
    print("\n  Testing missing 'waveform' field...")
    response = requests.post(infer_url, json={}, headers={'Content-Type': 'application/json'})
    print(f"    Status: {response.status_code} - {response.json().get('error', 'Unknown')}")
    
    print("\n  Testing waveform too short (< 40 samples)...")
    response = requests.post(infer_url, json={'waveform': [80, 85, 90]}, headers={'Content-Type': 'application/json'})
    print(f"    Status: {response.status_code} - {response.json().get('error', 'Unknown')}")
    
    print("\n  Testing non-array waveform...")
    response = requests.post(infer_url, json={'waveform': 'invalid'}, headers={'Content-Type': 'application/json'})
    print(f"    Status: {response.status_code} - {response.json().get('error', 'Unknown')}")
    
    print("\n" + "=" * 70)
    print("Test suite complete!")
    print("=" * 70)
    
    return True


if __name__ == '__main__':
    base_url = sys.argv[1] if len(sys.argv) > 1 else 'http://localhost:5000'
    success = test_param_inference(base_url)
    sys.exit(0 if success else 1)
