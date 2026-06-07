import os
import torch
import numpy as np
from flask import Flask, request, jsonify

from abp_generator import normalize_waveform, denormalize_waveform
from cardiovascular_model import CardiovascularForwardModel, denormalize_parameters
from models import create_model, mc_predict, compute_uncertainty


app = Flask(__name__)

MODEL_DIR = 'models'
DEFAULT_MODEL_PATH = os.path.join(MODEL_DIR, 'abp_lstm_encoder_decoder_best.pth')
FALLBACK_MODEL_PATH = os.path.join(MODEL_DIR, 'abp_lstm_simple_best.pth')
PARAM_MODEL_PATH = os.path.join(MODEL_DIR, 'abp_param_inference_best.pth')

model = None
model_config = None
param_model = None
param_model_config = None
forward_model = CardiovascularForwardModel(sample_rate=100)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_model(model_path=None):
    global model, model_config
    
    if model_path is None:
        if os.path.exists(DEFAULT_MODEL_PATH):
            model_path = DEFAULT_MODEL_PATH
        elif os.path.exists(FALLBACK_MODEL_PATH):
            model_path = FALLBACK_MODEL_PATH
        else:
            model_path = None
    
    if model_path and os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        model_type = checkpoint['model_type']
        model_kwargs = checkpoint.get('model_kwargs', {})
        
        model = create_model(model_type=model_type, **model_kwargs)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        
        model_config = {
            'model_type': model_type,
            'seq_len': checkpoint.get('seq_len', 400),
            'target_len': checkpoint.get('target_len', 100),
            'model_path': model_path
        }
        print(f"Prediction model loaded from {model_path}")
        print(f"Model type: {model_type}, target_len: {model_config['target_len']}")
    else:
        print("No pre-trained prediction model found. Using fallback prediction method.")
        model_config = {
            'model_type': 'fallback',
            'seq_len': 400,
            'target_len': 100
        }


def load_param_model(model_path=None):
    global param_model, param_model_config
    
    if model_path is None:
        model_path = PARAM_MODEL_PATH
    
    if model_path and os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        model_type = checkpoint['model_type']
        model_kwargs = checkpoint.get('model_kwargs', {})
        
        param_model = create_model(model_type=model_type, **model_kwargs)
        param_model.load_state_dict(checkpoint['model_state_dict'])
        param_model.to(device)
        param_model.eval()
        
        param_model_config = {
            'model_type': model_type,
            'seq_len': checkpoint.get('seq_len', 400),
            'model_path': model_path
        }
        print(f"Parameter inference model loaded from {model_path}")
        print(f"Model type: {model_type}")
    else:
        print("No parameter inference model found. Using heuristic fallback.")
        param_model_config = {
            'model_type': 'fallback',
            'seq_len': 400
        }


def fallback_predict(input_wave, target_len):
    n = len(input_wave)
    if n < 10:
        return np.full(target_len, np.mean(input_wave) if n > 0 else 80.0)
    
    last_cycle = input_wave[-int(n * 0.3):]
    mean_val = np.mean(input_wave)
    std_val = np.std(input_wave)
    
    cycle_len = len(last_cycle)
    if cycle_len < target_len:
        repeats = (target_len // cycle_len) + 1
        prediction = np.tile(last_cycle, repeats)[:target_len]
    else:
        prediction = last_cycle[:target_len].copy()
    
    noise = np.random.normal(0, std_val * 0.05, target_len)
    prediction = prediction + noise
    
    alpha = np.linspace(0, 0.3, target_len)
    prediction = (1 - alpha) * prediction + alpha * mean_val
    
    return prediction


def predict_waveform_with_uncertainty(input_wave, n_mc_samples=15):
    input_array = np.array(input_wave, dtype=np.float64)
    input_len = len(input_array)
    target_len = max(10, input_len // 4)
    
    if model is not None and model_config['model_type'] != 'fallback':
        normalized_input, mean_val, std_val = normalize_waveform(input_array)
        
        if len(normalized_input) > model_config['seq_len']:
            normalized_input = normalized_input[-model_config['seq_len']:]
        elif len(normalized_input) < model_config['seq_len']:
            padding = np.zeros(model_config['seq_len'] - len(normalized_input))
            normalized_input = np.concatenate([padding, normalized_input])
        
        input_tensor = torch.FloatTensor(normalized_input).unsqueeze(0).to(device)
        
        mc_predictions = mc_predict(model, input_tensor, n_samples=n_mc_samples)
        mean_pred, std_pred, var_pred = compute_uncertainty(mc_predictions, axis=0)
        
        normalized_mean = mean_pred.squeeze(0).cpu().numpy()
        normalized_std = std_pred.squeeze(0).cpu().numpy()
        
        if len(normalized_mean) > target_len:
            normalized_mean = normalized_mean[:target_len]
            normalized_std = normalized_std[:target_len]
        elif len(normalized_mean) < target_len:
            last_mean = normalized_mean[-1]
            last_std = normalized_std[-1]
            pad_mean = np.full(target_len - len(normalized_mean), last_mean)
            pad_std = np.full(target_len - len(normalized_std), last_std)
            normalized_mean = np.concatenate([normalized_mean, pad_mean])
            normalized_std = np.concatenate([normalized_std, pad_std])
        
        prediction = denormalize_waveform(normalized_mean, mean_val, std_val)
        prediction_std = normalized_std * std_val
        prediction_var = prediction_std ** 2
        
        uncertainty = {
            'method': 'monte_carlo_dropout',
            'n_samples': n_mc_samples,
            'std': prediction_std.tolist(),
            'variance': prediction_var.tolist(),
            'mean_std': float(np.mean(prediction_std)),
            'max_std': float(np.max(prediction_std)),
            'confidence_score': float(max(0.0, min(1.0, 1.0 - np.mean(prediction_std) / 20.0)))
        }
    else:
        prediction = fallback_predict(input_array, target_len)
        baseline_std = np.std(input_array) * 0.15
        uncertainty = {
            'method': 'heuristic_fallback',
            'n_samples': 1,
            'std': np.full(target_len, baseline_std).tolist(),
            'variance': np.full(target_len, baseline_std ** 2).tolist(),
            'mean_std': float(baseline_std),
            'max_std': float(baseline_std),
            'confidence_score': 0.5
        }
    
    return prediction.tolist(), uncertainty


def predict_waveform(input_wave):
    prediction, _ = predict_waveform_with_uncertainty(input_wave, n_mc_samples=1)
    return prediction


@app.route('/predict_pulse', methods=['POST'])
def predict_pulse():
    try:
        data = request.get_json()
        
        if data is None:
            return jsonify({'error': 'Invalid JSON'}), 400
        
        if 'waveform' not in data:
            return jsonify({'error': 'Missing required field: waveform'}), 400
        
        waveform = data['waveform']
        
        if not isinstance(waveform, list):
            return jsonify({'error': 'waveform must be an array of numbers'}), 400
        
        if len(waveform) < 20:
            return jsonify({'error': 'waveform array must have at least 20 samples'}), 400
        
        try:
            waveform = [float(x) for x in waveform]
        except (ValueError, TypeError):
            return jsonify({'error': 'waveform array must contain only numbers'}), 400
        
        prediction, uncertainty = predict_waveform_with_uncertainty(waveform)
        
        response = {
            'input_length': len(waveform),
            'prediction_length': len(prediction),
            'prediction': prediction,
            'uncertainty': uncertainty,
            'model_type': model_config['model_type'] if model_config else 'fallback'
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        return jsonify({'error': f'Internal server error: {str(e)}'}), 500


def infer_parameters_heuristic(waveform):
    """
    启发式参数推断（无模型时的fallback）
    """
    features = forward_model.extract_waveform_features(waveform)
    
    hr = features['heart_rate']
    systolic = features['systolic']
    diastolic = features['diastolic']
    map_val = features['mean_pressure']
    
    pulse_pressure = systolic - diastolic
    sv = pulse_pressure * 1.2 + 40
    sv = np.clip(sv, 50, 110)
    
    co = sv * hr / 1000.0
    svr = (map_val - 8) * 80 / co if co > 0 else 1200
    svr = np.clip(svr, 700, 1800)
    
    return {
        'heart_rate': float(hr),
        'stroke_volume': float(sv),
        'systemic_vascular_resistance': float(svr)
    }


def infer_parameters_with_uncertainty(waveform, n_mc_samples=20):
    """
    使用深度学习模型推断心血管参数（含不确定性估计）
    """
    input_array = np.array(waveform, dtype=np.float64)
    
    if param_model is not None and param_model_config['model_type'] != 'fallback':
        normalized_input, _, _ = normalize_waveform(input_array)
        
        seq_len = param_model_config['seq_len']
        if len(normalized_input) > seq_len:
            normalized_input = normalized_input[-seq_len:]
        elif len(normalized_input) < seq_len:
            padding = np.zeros(seq_len - len(normalized_input))
            normalized_input = np.concatenate([padding, normalized_input])
        
        input_tensor = torch.FloatTensor(normalized_input).unsqueeze(0).to(device)
        
        mc_predictions = mc_predict(param_model, input_tensor, n_samples=n_mc_samples)
        mean_pred, std_pred, var_pred = compute_uncertainty(mc_predictions, axis=0)
        
        norm_params_mean = mean_pred.squeeze(0).cpu().numpy()
        norm_params_std = std_pred.squeeze(0).cpu().numpy()
        
        params_mean = denormalize_parameters(norm_params_mean)
        param_ranges = np.array([70, 80, 1400])
        params_std = norm_params_std * param_ranges
        
        param_names = ['heart_rate', 'stroke_volume', 'systemic_vascular_resistance']
        params = {}
        params_uncertainty = {}
        
        for i, name in enumerate(param_names):
            params[name] = float(np.clip(params_mean[i], 50, 120) if i == 0 else 
                                  np.clip(params_mean[i], 40, 120) if i == 1 else
                                  np.clip(params_mean[i], 600, 2000))
            params_uncertainty[name] = {
                'std': float(params_std[i]),
                'variance': float(params_std[i] ** 2),
                'confidence_interval': [
                    float(params[name] - 1.96 * params_std[i]),
                    float(params[name] + 1.96 * params_std[i])
                ]
            }
        
        avg_std = np.mean(params_std / param_ranges)
        confidence_score = float(max(0.0, min(1.0, 1.0 - avg_std * 3)))
        
        uncertainty = {
            'method': 'monte_carlo_dropout',
            'n_samples': n_mc_samples,
            'per_parameter': params_uncertainty,
            'overall_confidence_score': confidence_score
        }
    else:
        params = infer_parameters_heuristic(input_array)
        uncertainty = {
            'method': 'heuristic_fallback',
            'n_samples': 1,
            'per_parameter': {
                'heart_rate': {'std': 5.0, 'variance': 25.0, 'confidence_interval': [params['heart_rate'] - 10, params['heart_rate'] + 10]},
                'stroke_volume': {'std': 8.0, 'variance': 64.0, 'confidence_interval': [params['stroke_volume'] - 16, params['stroke_volume'] + 16]},
                'systemic_vascular_resistance': {'std': 150.0, 'variance': 22500.0, 'confidence_interval': [params['systemic_vascular_resistance'] - 300, params['systemic_vascular_resistance'] + 300]}
            },
            'overall_confidence_score': 0.6
        }
    
    return params, uncertainty


def infer_parameters(waveform):
    params, _ = infer_parameters_with_uncertainty(waveform, n_mc_samples=1)
    return params


@app.route('/infer_params', methods=['POST'])
def infer_params():
    """
    从ABP波形推断心血管参数
    输入：JSON格式的波形数组
    输出：包含心率、每搏输出量、外周阻力的JSON
    """
    try:
        data = request.get_json()
        
        if data is None:
            return jsonify({'error': 'Invalid JSON'}), 400
        
        if 'waveform' not in data:
            return jsonify({'error': 'Missing required field: waveform'}), 400
        
        waveform = data['waveform']
        
        if not isinstance(waveform, list):
            return jsonify({'error': 'waveform must be an array of numbers'}), 400
        
        if len(waveform) < 40:
            return jsonify({'error': 'waveform array must have at least 40 samples for parameter inference'}), 400
        
        try:
            waveform = [float(x) for x in waveform]
        except (ValueError, TypeError):
            return jsonify({'error': 'waveform array must contain only numbers'}), 400
        
        params, uncertainty = infer_parameters_with_uncertainty(waveform)
        
        waveform_features = forward_model.extract_waveform_features(np.array(waveform))
        
        per_param_uncertainty = uncertainty.get('per_parameter', {})
        
        response = {
            'cardiovascular_parameters': {
                'heart_rate': {
                    'value': round(params['heart_rate'], 2),
                    'unit': 'bpm',
                    'normal_range': [60, 100],
                    'uncertainty': {
                        'std': round(per_param_uncertainty.get('heart_rate', {}).get('std', 0), 3),
                        'confidence_interval': [
                            round(x, 2) for x in per_param_uncertainty.get('heart_rate', {}).get('confidence_interval', [0, 0])
                        ]
                    }
                },
                'stroke_volume': {
                    'value': round(params['stroke_volume'], 2),
                    'unit': 'mL',
                    'normal_range': [60, 100],
                    'uncertainty': {
                        'std': round(per_param_uncertainty.get('stroke_volume', {}).get('std', 0), 3),
                        'confidence_interval': [
                            round(x, 2) for x in per_param_uncertainty.get('stroke_volume', {}).get('confidence_interval', [0, 0])
                        ]
                    }
                },
                'systemic_vascular_resistance': {
                    'value': round(params['systemic_vascular_resistance'], 2),
                    'unit': 'dyn·s·cm^-5',
                    'normal_range': [800, 1600],
                    'uncertainty': {
                        'std': round(per_param_uncertainty.get('systemic_vascular_resistance', {}).get('std', 0), 2),
                        'confidence_interval': [
                            round(x, 2) for x in per_param_uncertainty.get('systemic_vascular_resistance', {}).get('confidence_interval', [0, 0])
                        ]
                    }
                }
            },
            'waveform_features': {
                'systolic_bp': round(waveform_features['systolic'], 2),
                'diastolic_bp': round(waveform_features['diastolic'], 2),
                'mean_arterial_pressure': round(waveform_features['mean_pressure'], 2),
                'pulse_pressure': round(waveform_features['systolic'] - waveform_features['diastolic'], 2)
            },
            'uncertainty': {
                'method': uncertainty.get('method', 'unknown'),
                'n_mc_samples': uncertainty.get('n_samples', 1),
                'overall_confidence_score': round(uncertainty.get('overall_confidence_score', 0), 4)
            },
            'input_length': len(waveform),
            'model_type': param_model_config['model_type'] if param_model_config else 'fallback'
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        return jsonify({'error': f'Internal server error: {str(e)}'}), 500


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy',
        'prediction_model_loaded': model is not None,
        'prediction_model_type': model_config['model_type'] if model_config else None,
        'param_model_loaded': param_model is not None,
        'param_model_type': param_model_config['model_type'] if param_model_config else None
    }), 200


def initialize_app():
    load_model()
    load_param_model()


if __name__ == '__main__':
    initialize_app()
    app.run(host='0.0.0.0', port=5000, debug=False)
