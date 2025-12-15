import torch
import torch.nn as nn

class WirelessChannel(nn.Module):
    """
    Simulates a wireless channel with Additive White Gaussian Noise (AWGN).
    """
    def __init__(self, snr_db: float = 20.0):
        """
        Args:
            snr_db: Signal-to-Noise Ratio in decibels (dB).
        """
        super().__init__()
        self.snr_db = snr_db

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Adds Gaussian noise to the input tensor based on the specified SNR.
        
        Args:
            x: Input signal tensor.
            
        Returns:
            Noisy signal tensor: x + n
        """
        # Calculate signal power (mean squared value)
        # We calculate power per batch element or globally? 
        # Usually AWGN is defined relative to the average power of the signal.
        sig_power = torch.mean(x ** 2)
        
        # Avoid division by zero if signal is all zeros
        if sig_power == 0:
            return x

        # Convert SNR from dB to linear scale
        # SNR_db = 10 * log10(P_signal / P_noise)
        # => P_noise = P_signal / 10^(SNR_db / 10)
        snr_linear = 10 ** (self.snr_db / 10.0)
        noise_power = sig_power / snr_linear
        
        # Generate noise
        # n ~ N(0, sqrt(noise_power))
        noise_std = torch.sqrt(noise_power)
        
        # Create noise with the same shape and device as input
        noise = torch.randn_like(x) * noise_std
        
        return x + noise
