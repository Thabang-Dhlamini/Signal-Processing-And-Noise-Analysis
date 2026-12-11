import numpy as np
import matplotlib.pyplot as plt
from scipy import signal  #signal:- module that gives all tools necessary for signal processing eg: Fourier Transforms

time = np.linspace(0, 10, 1000)
signal_clean = np.sin(2*np.pi*time) + 0.5 * np.sin(6*np.pi*time) # my signal

plt.plot(time, signal_clean)
plt.xlabel("time (s)")
plt.ylabel("Amplitude")
plt.title("My Signal")
plt.savefig("clean_signal.png")

np.random.seed(42)
data = np.random.normal(0,1,1000)

plt.figure()
plt.plot(time, data)
plt.xlabel("time (s)")
plt.ylabel("Random Value")
plt.title("Generated Random Data")
plt.savefig("random_data.png")
plt.close()

noisy_signal = signal_clean + data

#print(np.mean(data), np.std(data), np.min(data), np.max(data))

plt.figure()
plt.plot(time, noisy_signal)
plt.xlabel("time (s)")
plt.ylabel("Amplitude")
plt.title("Noisy Signal")
plt.savefig("noisy.png")
plt.close()

plt.figure()
plt.hist(data, bins=30)
plt.xlabel("Noise Value")
plt.ylabel("Frequency")
plt.title("Distribution of random noise")
plt.savefig("noise_distribution.png") 
plt.close()

#signal processing begins here

fft_result = np.fft.fft(noisy_signal) #transforms the signal into something representing frequecies contained in that signal

sample_spacing = time[1]-time[0] #interval
frequencies = np.fft.fftfreq(len(noisy_signal), sample_spacing)

magnitude = np.abs(fft_result) / len(noisy_signal)

plt.figure()
plt.plot(frequencies[frequencies >= 0], magnitude[frequencies >= 0])
plt.xlabel("Frequency (H)")
plt.ylabel("Magnitude")
plt.title("FFT")
plt.xlim(0, 10)
plt.savefig("fft.png")
plt.close()

peaks = signal.find_peaks(magnitude[frequencies >= 0], height=0.2)[0]
peak_frequencies = frequencies[frequencies >= 0][peaks]

print(peak_frequencies)

frequency_mask = (np.abs(frequencies - 1)<0.1) | (np.abs(frequencies - 3)<0.1)
filtered_fft = fft_result * frequency_mask

recovered_signal = np.fft.ifft(filtered_fft)
recovered_signal = np.real(recovered_signal)

plt.figure()
plt.plot(time, recovered_signal)
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.title("Recovered Signal")
plt.savefig("recovered.png")
plt.close()

#comparing the retrieved signal and the original signal visually
plt.figure()
plt.plot(time, signal_clean)
plt.plot(time, recovered_signal)
plt.xlabel("time (s)")
plt.ylabel("amplitude")
plt.title("Real signal vs Recovered signal")
plt.savefig("comparison.png")
plt.close()

error = signal_clean - recovered_signal
rmse = np.sqrt(np.mean(error**2)) #calculating the roo mean square error
print(rmse)

correlation = np.corrcoef(signal_clean, recovered_signal)[0,1]
print(correlation)

plt.figure()
plt.plot(time, signal_clean, label="Original Signal")
plt.plot(time, noisy_signal, label="Noisy Signal", alpha=0.5)
plt.plot(time, recovered_signal, label="Recovered Signal")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.title("Signal Recovery After Filtering")
plt.legend()
plt.savefig("signal_comparison.png")
plt.close()

#SNR (Signal to Noise Ratio) calculations for before and after filtering

snr_before = 10 * np.log10(np.mean(signal_clean ** 2)/np.mean(data ** 2))
print(snr_before)

snr_after = 10 * np.log10(np.mean(signal_clean**2)/np.mean((recovered_signal - signal_clean)**2))
print(snr_after)

snr_improvement = snr_after - snr_before
print(snr_improvement)