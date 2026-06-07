import numpy as np
from scipy import signal


class CardiovascularForwardModel:
    """
    正向生理模型：从心血管参数生成动脉血压波形。
    基于简化的Windkessel模型和脉搏波传播模型。
    """
    
    def __init__(self, sample_rate=100):
        self.sample_rate = sample_rate
    
    def generate_waveform_from_params(self, heart_rate=75, stroke_volume=70, 
                                      systemic_vascular_resistance=1200,
                                      arterial_compliance=1.5, duration=4.0,
                                      noise_level=1.5):
        """
        从心血管参数生成ABP波形。
        
        参数:
            heart_rate: 心率 (bpm), 正常范围 60-100
            stroke_volume: 每搏输出量 (mL), 正常范围 60-100
            systemic_vascular_resistance: 外周阻力 (dyn·s·cm^-5), 正常范围 800-1600
            arterial_compliance: 动脉顺应性 (mL/mmHg), 正常范围 1.0-2.5
            duration: 波形持续时间 (秒)
            noise_level: 噪声水平
        """
        period = 60.0 / heart_rate
        n_samples = int(duration * self.sample_rate)
        t = np.arange(n_samples) / self.sample_rate
        
        mean_arterial_pressure = (stroke_volume * heart_rate / 60.0) * systemic_vascular_resistance / 100.0 + 30
        mean_arterial_pressure = np.clip(mean_arterial_pressure, 50, 150)
        
        pulse_pressure = stroke_volume / arterial_compliance
        systolic = mean_arterial_pressure + pulse_pressure * 0.6
        diastolic = mean_arterial_pressure - pulse_pressure * 0.4
        
        wave = np.zeros(n_samples)
        current_time = 0.0
        
        while current_time < duration:
            beat_start_idx = int(current_time * self.sample_rate)
            beat_samples = int(period * self.sample_rate)
            beat_end_idx = min(beat_start_idx + beat_samples, n_samples)
            actual_samples = beat_end_idx - beat_start_idx
            
            if actual_samples <= 0:
                break
            
            phase = np.linspace(0, 1, actual_samples, endpoint=False)
            
            systolic_phase = phase < 0.3
            diastolic_phase = phase >= 0.3
            
            beat = np.zeros(actual_samples)
            
            peak_pos = 0.15
            rise_time = 0.1
            beat[systolic_phase] = np.exp(-((phase[systolic_phase] - peak_pos) ** 2) / (rise_time ** 2))
            
            decay_constant = systemic_vascular_resistance * arterial_compliance / 1000.0
            decay = np.exp(-(phase[diastolic_phase] - 0.3) / max(decay_constant, 0.05))
            
            notch_depth = 0.12 + 0.05 * (systemic_vascular_resistance - 1200) / 800
            notch_depth = np.clip(notch_depth, 0.05, 0.2)
            notch_pos = 0.42 + 0.03 * (heart_rate - 75) / 25
            notch_pos = np.clip(notch_pos, 0.38, 0.48)
            notch_width = 0.07
            
            notch = -notch_depth * np.exp(-((phase[diastolic_phase] - notch_pos) ** 2) / (notch_width ** 2))
            
            rebound_pos = notch_pos + 0.07
            rebound_height = 0.08 + 0.02 * (arterial_compliance - 1.5) / 1.0
            rebound = rebound_height * np.exp(-((phase[diastolic_phase] - rebound_pos) ** 2) / (0.05 ** 2))
            
            beat[diastolic_phase] = decay + notch + rebound
            
            beat = beat / beat.max()
            beat = diastolic + beat * (systolic - diastolic)
            
            wave[beat_start_idx:beat_end_idx] = beat
            current_time += period
        
        resp_rate = 0.25
        resp_amp = 2.0 + 0.5 * (stroke_volume - 70) / 30
        resp_modulation = resp_amp * np.sin(2 * np.pi * resp_rate * t)
        wave = wave + resp_modulation
        
        noise = np.random.normal(0, noise_level, n_samples)
        wave = wave + noise
        
        b, a = signal.butter(4, 15, btype='low', fs=self.sample_rate)
        wave = signal.filtfilt(b, a, wave)
        
        wave = np.clip(wave, 40, 200)
        
        return wave, t
    
    def generate_parameter_dataset(self, n_samples=2000, seq_len=400):
        """
        生成（波形，参数）对的数据集用于训练逆向模型。
        """
        waveforms = []
        parameters = []
        
        param_ranges = {
            'heart_rate': (55, 110),
            'stroke_volume': (50, 110),
            'systemic_vascular_resistance': (700, 1800),
            'arterial_compliance': (0.8, 2.8)
        }
        
        duration = (seq_len / self.sample_rate) + 1.0
        
        for i in range(n_samples):
            hr = np.random.uniform(*param_ranges['heart_rate'])
            sv = np.random.uniform(*param_ranges['stroke_volume'])
            svr = np.random.uniform(*param_ranges['systemic_vascular_resistance'])
            ac = np.random.uniform(*param_ranges['arterial_compliance'])
            
            wave, _ = self.generate_waveform_from_params(
                heart_rate=hr,
                stroke_volume=sv,
                systemic_vascular_resistance=svr,
                arterial_compliance=ac,
                duration=duration,
                noise_level=1.0 + np.random.uniform(0, 1.5)
            )
            
            start_idx = np.random.randint(0, len(wave) - seq_len)
            wave_segment = wave[start_idx:start_idx + seq_len]
            
            waveforms.append(wave_segment)
            parameters.append([hr, sv, svr])
        
        return np.array(waveforms), np.array(parameters)
    
    def extract_waveform_features(self, waveform):
        """
        从波形中提取启发式特征（用于基准对比）。
        """
        from scipy.signal import find_peaks
        
        peaks, peak_props = find_peaks(waveform, distance=int(0.4 * self.sample_rate), prominence=5)
        troughs, trough_props = find_peaks(-waveform, distance=int(0.4 * self.sample_rate), prominence=3)
        
        if len(peaks) < 2 or len(troughs) < 2:
            return {
                'heart_rate': 75,
                'systolic': 120,
                'diastolic': 80,
                'mean_pressure': 93
            }
        
        rr_intervals = np.diff(peaks) / self.sample_rate
        hr = 60.0 / np.mean(rr_intervals)
        
        systolic = np.mean(waveform[peaks])
        diastolic = np.mean(waveform[troughs])
        map_val = diastolic + (systolic - diastolic) / 3
        
        return {
            'heart_rate': float(hr),
            'systolic': float(systolic),
            'diastolic': float(diastolic),
            'mean_pressure': float(map_val)
        }


def normalize_parameters(params):
    """
    将参数归一化到[0, 1]范围。
    """
    param_min = np.array([50, 40, 600])
    param_max = np.array([120, 120, 2000])
    return (params - param_min) / (param_max - param_min)


def denormalize_parameters(norm_params):
    """
    将归一化的参数还原到原始范围。
    """
    param_min = np.array([50, 40, 600])
    param_max = np.array([120, 120, 2000])
    return norm_params * (param_max - param_min) + param_min
