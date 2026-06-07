import numpy as np
from scipy import signal


class ABPWaveformGenerator:
    def __init__(self, sample_rate=100):
        self.sample_rate = sample_rate

    def generate_single_pulse(self, heart_rate=75, systolic=120, diastolic=80, 
                              dicrotic_notch_depth=0.15, dicrotic_notch_position=0.45):
        period = 60.0 / heart_rate
        n_samples = int(period * self.sample_rate)
        t = np.linspace(0, period, n_samples, endpoint=False)
        
        pulse_pressure = systolic - diastolic
        mean_pressure = diastolic + pulse_pressure / 3
        
        phase = t / period
        
        systolic_phase = phase < 0.3
        peak_pos = 0.15
        
        wave = np.zeros_like(t)
        
        rise_slope = np.exp(-((phase[systolic_phase] - peak_pos) ** 2) / (0.08 ** 2))
        wave[systolic_phase] = rise_slope
        
        diastolic_phase = phase >= 0.3
        decay = np.exp(-(phase[diastolic_phase] - 0.3) / 0.25)
        
        notch_width = 0.08
        notch_center = dicrotic_notch_position
        notch = -dicrotic_notch_depth * np.exp(-((phase[diastolic_phase] - notch_center) ** 2) / (notch_width ** 2))
        
        rebound_center = notch_center + 0.08
        rebound = 0.1 * np.exp(-((phase[diastolic_phase] - rebound_center) ** 2) / (0.06 ** 2))
        
        wave[diastolic_phase] = decay + notch + rebound
        
        wave = wave / wave.max()
        wave = diastolic + wave * pulse_pressure
        
        return wave, t

    def generate_continuous_waveform(self, duration=10, heart_rate_range=(60, 100), 
                                     systolic_range=(100, 140), diastolic_range=(60, 90),
                                     noise_level=2.0, respiratory_amplitude=3.0,
                                     respiratory_rate=0.25):
        total_samples = int(duration * self.sample_rate)
        full_wave = np.zeros(total_samples)
        current_idx = 0
        
        while current_idx < total_samples:
            hr = np.random.uniform(*heart_rate_range)
            sys = np.random.uniform(*systolic_range)
            dia = np.random.uniform(*diastolic_range)
            notch_depth = np.random.uniform(0.1, 0.2)
            notch_pos = np.random.uniform(0.4, 0.5)
            
            pulse, _ = self.generate_single_pulse(hr, sys, dia, notch_depth, notch_pos)
            
            if current_idx + len(pulse) > total_samples:
                pulse = pulse[:total_samples - current_idx]
            
            full_wave[current_idx:current_idx + len(pulse)] = pulse
            current_idx += len(pulse)
        
        t = np.arange(total_samples) / self.sample_rate
        resp_modulation = respiratory_amplitude * np.sin(2 * np.pi * respiratory_rate * t)
        full_wave = full_wave + resp_modulation
        
        noise = np.random.normal(0, noise_level, total_samples)
        full_wave = full_wave + noise
        
        b, a = signal.butter(4, 15, btype='low', fs=self.sample_rate)
        full_wave = signal.filtfilt(b, a, full_wave)
        
        return full_wave, t

    def generate_dataset(self, n_samples=1000, seq_len=400, target_len=100):
        X, y = [], []
        
        for _ in range(n_samples):
            duration = (seq_len + target_len) / self.sample_rate + 2
            wave, _ = self.generate_continuous_waveform(duration=duration)
            
            start_idx = np.random.randint(0, len(wave) - seq_len - target_len)
            
            input_seq = wave[start_idx:start_idx + seq_len]
            target_seq = wave[start_idx + seq_len:start_idx + seq_len + target_len]
            
            X.append(input_seq)
            y.append(target_seq)
        
        return np.array(X), np.array(y)


def normalize_waveform(wave):
    mean = np.mean(wave)
    std = np.std(wave)
    if std < 1e-6:
        std = 1.0
    return (wave - mean) / std, mean, std


def denormalize_waveform(wave, mean, std):
    return wave * std + mean
