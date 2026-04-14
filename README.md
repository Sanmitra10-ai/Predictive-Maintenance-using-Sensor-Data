# Predictive-Maintenance-using-Sensor-Data
## STEP 1 — EDA Findings
- Dataset: CWRU Bearing Dataset, 48k sampling rate, load condition 1
- 4600 samples across 10 balanced classes (460 each)
- Each sample is a 32×32 spectrogram (time-frequency representation)
- Key finding: Normal bearings show significantly lower signal energy (0.053)
  vs faulty bearings (0.10–0.67)
- Outer race faults showed non-monotonic energy behavior across severity levels
