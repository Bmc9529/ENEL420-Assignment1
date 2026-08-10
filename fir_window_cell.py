# ---------------------------------------------------------------------------
# Task 4/5: Window-method FIR notch filter
#   - Lower interference frequency : scipy.signal.firwin (built-in)
#   - Higher interference frequency: hand-derived bandstop + Kaiser window
#   - The two stages are cascaded (convolved) into one filter.
# ---------------------------------------------------------------------------

# --- Stage 1: hand-derived notch for the HIGHER interference frequency ------
f1_upper = (interference_freqs[1] - NOTCH_BANDWIDTH_FIR / 2) / fs
f2_upper = (interference_freqs[1] + NOTCH_BANDWIDTH_FIR / 2) / fs

n = np.arange(FIR_ORDER) - (FIR_ORDER - 1) / 2

# Kaiser window, w(n) = I0(BETA*sqrt(1-(2n/(N-1))^2)) / I0(BETA)
window_function = (
    scipy.special.i0(BETA * np.sqrt(1 - ((2 * np.arange(FIR_ORDER) / (FIR_ORDER - 1)) - 1) ** 2))
    / scipy.special.i0(BETA)
)

# Ideal bandstop impulse response (allpass - bandpass); n = 0 handled separately.
impulse_response = (2 * f1_upper * np.sinc(2 * f1_upper * n)
                    - 2 * f2_upper * np.sinc(2 * f2_upper * n))
impulse_response[n == 0] = 1 - 2 * (f2_upper - f1_upper)

upper_fir_coefficients = impulse_response * window_function

# --- Stage 2: built-in notch for the LOWER interference frequency -----------
# NOTE: cutoffs are given in Hz, so fs=fs must be passed.
lower_fir_coefficients = scipy.signal.firwin(
    FIR_ORDER,
    [interference_freqs[0] - NOTCH_BANDWIDTH_FIR / 2,
     interference_freqs[0] + NOTCH_BANDWIDTH_FIR / 2],
    pass_zero=True, window=('kaiser', BETA), fs=fs)

# --- Cascade the two stages -------------------------------------------------
window_fir_coefficients = np.convolve(upper_fir_coefficients, lower_fir_coefficients)

print(f"Stage taps: {FIR_ORDER} + {FIR_ORDER}  ->  cascade = "
      f"{len(window_fir_coefficients)} taps (limit 512)")
print(f"Per-stage transition width: {C * fs / FIR_ORDER:.1f} Hz")
print(f"Notch bandwidth: {NOTCH_BANDWIDTH_FIR:.0f} Hz")

# --- Filter magnitude and phase response ------------------------------------
w, h = scipy.signal.freqz(window_fir_coefficients, worN=8192, fs=fs)
mag_db = 20 * np.log10(np.abs(h) + 1e-12)
phase_deg = np.unwrap(np.angle(h)) * 180 / np.pi

fig, (ax_mag, ax_phase) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
ax_mag.plot(w, mag_db, linewidth=0.9)
ax_mag.set_ylabel('Magnitude (dB)')
ax_mag.set_title('Window Method FIR Filter - Magnitude & Phase Response')
ax_mag.grid(True, alpha=0.3)
ax_phase.plot(w, phase_deg, linewidth=0.9)
ax_phase.set_ylabel('Phase (degrees)')
ax_phase.set_xlabel('Frequency (Hz)')
ax_phase.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('window_fir_response.png', dpi=150)
plt.show()

# --- Apply the filter -------------------------------------------------------
window_filtered_signal = scipy.signal.lfilter(window_fir_coefficients, 1.0, audio_signal)

# --- Spectra: computed identically so the dB scales are comparable ----------
N_fft = len(audio_signal)
X = np.fft.rfft(audio_signal)                 # before filtering
Y = np.fft.rfft(window_filtered_signal)       # after filtering
freqs = np.fft.rfftfreq(N_fft, d=1 / fs)

mag_db_before = 20 * np.log10(np.abs(X) / N_fft + 1e-12)
mag_db_after = 20 * np.log10(np.abs(Y) / N_fft + 1e-12)

# --- Task 6: peak attenuation at BOTH interference frequencies --------------
for interference_frequency in interference_freqs:
    idx = np.argmin(np.abs(freqs - interference_frequency))
    peak_attenuation_db = (20 * np.log10(np.abs(X[idx]))
                           - 20 * np.log10(np.abs(Y[idx])))
    print(f"Peak attenuation at {freqs[idx]:8.2f} Hz: {peak_attenuation_db:7.2f} dB")

# --- Task 7: power (variance) estimates -------------------------------------
# The startup transient lasts the full filter length, not just the group delay.
transient_samples = len(window_fir_coefficients)
group_delay_samples = (len(window_fir_coefficients) - 1) // 2
settled = window_filtered_signal[transient_samples:]

total_power = np.var(audio_signal)
signal_power = np.var(settled)
interference_power = total_power - signal_power

print(f"\nVar(signal + interference) = {total_power:.6e}")
print(f"Var(signal), filtered      = {signal_power:.6e}")
print(f"Var(interference)          = {interference_power:.6e}")
print(f"Estimated SNR              = {10 * np.log10(signal_power / interference_power):.2f} dB")

# --- Before/after spectrum comparison ---------------------------------------
plt.figure(figsize=(12, 4))
plt.plot(freqs, mag_db_before, linewidth=0.9, label='Before filtering')
plt.plot(freqs, mag_db_after, linewidth=0.9, color='orange', label='After filtering')
for interference_frequency in interference_freqs:
    plt.axvline(interference_frequency, color='grey', linestyle='--', linewidth=0.8)
plt.title(f"Window FIR: Spectrum Before and After Filtering "
          f"(0 to {fmax_display:.0f} Hz)")
plt.xlim(0, fmax_display)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude (dB)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# --- Filtered time-domain signal (Task 5) -----------------------------------
plt.figure(figsize=(12, 4))
plt.plot(t, window_filtered_signal, linewidth=0.8)
plt.title("Time-Domain Signal After Window FIR Filtering")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude (unitless)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# --- Playback: before vs after ----------------------------------------------
# The filtered signal is ~100x quieter than the input (the interference carried
# almost all the power), so it must be normalised or it is inaudible.
playback = window_filtered_signal[transient_samples:]            # drop filter transient
playback_gain = 1.0 / np.max(np.abs(playback))
playback = playback * playback_gain                              # normalise to +/-1

print("Original (corrupted):")
display(Audio(audio_signal, rate=fs, normalize=False))
print(f"Window FIR filtered (playback gain x{playback_gain:.0f}):")
display(Audio(playback, rate=fs, normalize=False))
