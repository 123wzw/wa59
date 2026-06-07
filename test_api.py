#!/usr/bin/env python
"""
Test script for the ABP prediction API.
Generates sample ABP waveform and tests the /predict_pulse endpoint.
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


def test_api(base_url='http://localhost:5000'):
    print("=" * 60)
    print("Testing ABP Waveform Prediction API")
    print("=" * 60)
    
    health_url = f"{base_url}/health"
    predict_url = f"{base_url}/predict_pulse"
    
    print("\n[1] Testing /health endpoint...")
    try:
        response = requests.get(health_url, timeout=5)
        if response.status_code == 200:
            health_data = response.json()
            print(f"    Status: {response.status_code} OK")
            print(f"    Model loaded: {health_data.get('model_loaded')}")
            print(f"    Model type: {health_data.get('model_type')}")
        else:
            print(f"    Status: {response.status_code}")
            print(f"    Response: {response.text}")
    except requests.exceptions.ConnectionError:
        print("    ERROR: Could not connect to server. Is the Flask app running?")
        print("    Start it with: python app.py")
        return False
    except Exception as e:
        print(f"    ERROR: {e}")
        return False
    
    print("\n[2] Testing /predict_pulse endpoint...")
    
    test_lengths = [100, 200, 400, 800]
    
    for seq_len in test_lengths:
        print(f"\n  Testing with input length: {seq_len}")
        
        waveform = generate_test_waveform(seq_len)
        
        payload = {'waveform': waveform}
        
        try:
            start_time = time.time()
            response = requests.post(
                predict_url,
                json=payload,
                headers={'Content-Type': 'application/json'},
                timeout=10
            )
            elapsed = time.time() - start_time
            
            if response.status_code == 200:
                result = response.json()
                print(f"    Status: 200 OK ({elapsed:.2f}s)")
                print(f"    Input length: {result.get('input_length')}")
                print(f"    Prediction length: {result.get('prediction_length')}")
                print(f"    Model type: {result.get('model_type')}")
                print(f"    Expected pred length: {seq_len // 4}")
                
                pred = result.get('prediction', [])
                if len(pred) > 0:
                    pred_arr = np.array(pred)
                    print(f"    Prediction stats:")
                    print(f"      Min: {pred_arr.min():.2f}, Max: {pred_arr.max():.2f}")
                    print(f"      Mean: {pred_arr.mean():.2f}, Std: {pred_arr.std():.2f}")
            else:
                print(f"    Status: {response.status_code}")
                print(f"    Response: {response.text}")
                
        except Exception as e:
            print(f"    ERROR: {e}")
    
    print("\n[3] Testing error cases...")
    
    print("\n  Testing missing 'waveform' field...")
    response = requests.post(predict_url, json={}, headers={'Content-Type': 'application/json'})
    print(f"    Status: {response.status_code} - {response.json().get('error', 'Unknown')}")
    
    print("\n  Testing empty waveform...")
    response = requests.post(predict_url, json={'waveform': []}, headers={'Content-Type': 'application/json'})
    print(f"    Status: {response.status_code} - {response.json().get('error', 'Unknown')}")
    
    print("\n  Testing too short waveform...")
    response = requests.post(predict_url, json={'waveform': [1, 2, 3]}, headers={'Content-Type': 'application/json'})
    print(f"    Status: {response.status_code} - {response.json().get('error', 'Unknown')}")
    
    print("\n  Testing non-array waveform...")
    response = requests.post(predict_url, json={'waveform': 'not an array'}, headers={'Content-Type': 'application/json'})
    print(f"    Status: {response.status_code} - {response.json().get('error', 'Unknown')}")
    
    print("\n" + "=" * 60)
    print("Test suite complete!")
    print("=" * 60)
    
    return True


if __name__ == '__main__':
    base_url = sys.argv[1] if len(sys.argv) > 1 else 'http://localhost:5000'
    success = test_api(base_url)
    sys.exit(0 if success else 1)
